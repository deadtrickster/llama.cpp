// Do the LDS staging windows hold the same bytes as before the batched copy, and does the weight
// staging read exactly its own k-step, for every type and shape? Host side only: no device, no ROCm.
//
// This reimplements both staging mappings of ggml/src/ggml-cuda/moe-f16.cu:
//   moe_stage_act as it was (8 B per lane, a rolled loop over BN/16 passes of KS/32 slices) and as it
//     is (16 B per lane, BN/RPP passes with the whole k-step in flight), and
//   the regions moe_stage_weights reads per type, which must be the region exactly - not a byte more,
//     not a byte less, and aligned to the width of each access it uses.
//
//   g++ -O2 -std=c++17 -I ggml/include -I ggml/src probe-moe-stage.cpp -o /tmp/probe-moe-stage
//   /tmp/probe-moe-stage
//
// The block layouts come from ggml-common.h rather than from upstream's numbers: this fork's q4_K
// and q5_K differ from upstream in the scale decode, so every offset here is derived from the
// struct the kernel itself uses.
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>

// The kernel's constants, as it declares them (MOE_F16_ROWS / MOE_F16_KS / 256 threads / ACL 8).
static constexpr int ROWS = 128;
static constexpr int NTHR = 256;
static constexpr int ACL  = 8;            // halves per lane of the batched copy
static constexpr int OCL  = 4;            // halves per lane of the copy it replaces
static constexpr int KS_TREE = 64;        // MOE_F16_KS in this tree

static int n_fail = 0;

#define CHECK(cond, ...) do {                                          \
        if (!(cond)) {                                                 \
            printf("  FAIL %s:%d: ", __FILE__, __LINE__);               \
            printf(__VA_ARGS__);                                       \
            printf("\n");                                              \
            ++n_fail;                                                  \
        }                                                              \
    } while (0)

// One LDS cell of the activation slab, the half of the src1 window it holds, and how many copies
// landed on it. `src` is the index within the window, so a shifted copy cannot look equal.
struct Cell {
    bool written;
    long src;
    int  n;
};

struct ActMap {
    int xstr;
    std::vector<Cell> cell;
    ActMap(int rows, int xstr_) : xstr(xstr_), cell((size_t) rows * xstr_, Cell{false, -1, 0}) {}
    Cell & at(int row, int col) { return cell[(size_t) row * xstr + col]; }
};

// moe_stage_act as it was: 8 lanes per slab row, 4 halves each, KS/32 slices per k-step, passes of
// 16 rows, the loop bounded by ncols. Returns the read width in bytes per lane.
static int stage_act_old(ActMap & m, int KS, int BN, int ncols, const std::vector<int> & ids,
                         int * steep) {
    for (int tid = ROWS; tid < NTHR; ++tid) {
        const int idx = tid - ROWS;
        const int row0 = idx >> 3, col0 = (idx & 7) << 2;
        for (int p = 0; p < BN / 16 && row0 + p * 16 < ncols; ++p) {
            const int row = row0 + p * 16;
            for (int sub = 0; sub < KS / 32; ++sub) {
                const int col = sub * 32 + col0;
                for (int i = 0; i < OCL; ++i) {
                    Cell & c = m.at(row, col + i);
                    c.written = true;
                    c.src = (long) ids[row] * KS + col + i;     // sx1 is k, and k0 moves with it
                    c.n++;
                }
                if (col + OCL > *steep) *steep = col + OCL;
            }
        }
    }
    return OCL * 2;
}

// moe_stage_act as it is now. A dead column stages into the xstr-ACL tail of its own row, which the
// mma never reads, so the store picks an offset with a select instead of branching.
static int stage_act_new(ActMap & m, int KS, int BN, int ncols, const std::vector<int> & ids,
                         int * steep) {
    const int TPR  = KS / ACL;
    const int RPP  = (NTHR - ROWS) / TPR;
    const int PASS = BN / RPP;
    CHECK((NTHR - ROWS) % TPR == 0, "KS=%d: a pass does not tile a slab row", KS);
    CHECK(BN % RPP == 0, "KS=%d BN=%d: the passes do not tile the slab", KS, BN);

    for (int tid = ROWS; tid < NTHR; ++tid) {
        const int idx = tid - ROWS;
        const int row0 = idx / TPR, col0 = (idx % TPR) * ACL;
        for (int i = 0; i < PASS; ++i) {
            const int row = row0 + i * RPP;
            const int dst = row < ncols ? col0 : m.xstr - ACL;
            CHECK(dst + ACL <= m.xstr, "KS=%d BN=%d: a store leaves the slab row", KS, BN);
            CHECK((dst * 2) % 16 == 0, "KS=%d: the 16 B store is not 16 B aligned", KS);
            for (int j = 0; j < ACL; ++j) {
                Cell & c = m.at(row, dst + j);
                c.written = true;
                // A dead column reads a clamped id, so its value is meaningless: it must land in
                // the tail and nowhere else.
                c.src = row < ncols ? (long) ids[row] * KS + col0 + j : -2;
                c.n++;
            }
            if (col0 + ACL > *steep) *steep = col0 + ACL;
        }
    }
    return ACL * 2;
}

static void check_act(int KS, int BN) {
    const int XSTR = KS + 16;
    const int TPR  = KS / ACL;
    const int RPP  = (NTHR - ROWS) / TPR;
    if ((NTHR - ROWS) % TPR != 0 || BN % RPP != 0) {
        printf("act KS=%-3d BN=%-2d: not tilable (the kernel's static_assert refuses this pair)\n", KS, BN);
        return;
    }
    // A full tile and a seam tile: ncols bounds the staging, and the padding must stay untouched.
    for (int ncols : { BN, 12 }) {
        std::vector<int> ids(BN);
        for (int r = 0; r < BN; ++r) ids[r] = (r * 7 + 3) % 128;      // ids permute the src1 rows
        int os = 0, ns = 0;
        ActMap oldm(BN, XSTR), newm(BN, XSTR);
        const int okw = stage_act_old(oldm, KS, BN, ncols, ids, &os);
        const int nkw = stage_act_new(newm, KS, BN, ncols, ids, &ns);

        long cells = 0, mism = 0, dup = 0, touch = 0;
        for (int r = 0; r < BN; ++r) {
            for (int c = 0; c < XSTR; ++c) {
                const Cell & o = oldm.at(r, c), & n = newm.at(r, c);
                if (c < KS) {                       // the window the mma reads
                    ++cells;
                    if (o.written != n.written || o.src != n.src) ++mism;
                    if (n.n > 1 || o.n > 1) ++dup;
                    if (r >= ncols && (o.written || n.written)) ++touch;
                } else if (n.written && r < ncols) {
                    ++touch;                        // a live row's tail must stay clean
                }
            }
        }
        CHECK(mism == 0,  "KS=%d BN=%d ncols=%d: %ld of %ld window cells differ", KS, BN, ncols, mism, cells);
        CHECK(dup == 0,   "KS=%d BN=%d ncols=%d: %ld cells written twice", KS, BN, ncols, dup);
        CHECK(touch == 0, "KS=%d BN=%d ncols=%d: %ld cells outside the window touched", KS, BN, ncols, touch);
        CHECK(okw == 8,   "the old copy is 8 B per lane");
        CHECK(nkw == 16,  "the new copy is 16 B per lane");
        CHECK(ns <= KS,   "KS=%d BN=%d: a read ends at half %d of a %d-half step", KS, BN, ns, KS);
        CHECK(os <= KS,   "KS=%d BN=%d: the old read ends at half %d", KS, BN, os);
        CHECK((KS * 2) % 16 == 0, "KS=%d: a slab row stride is not 16 B aligned", KS);
        for (int k : { 640, 2560 }) {
            CHECK(k % KS == 0, "k=%d is not a multiple of KS=%d", k, KS);
        }
        printf("act KS=%-3d BN=%-2d ncols=%-2d: %5ld window cells, old %d B/lane, new %d B/lane, "
               "read ends at %d of %d\n", KS, BN, ncols, cells, okw, nkw, ns, KS);
    }
}

// One region moe_stage_weights reads, as the source writes it: offset within the row, length, and
// the width of the access. `exact` marks the regions whose length is the k-step's own size, so a
// byte count that differs from the type layout is a bug and not padding.
struct Region { long off, len; int width; bool exact; const char * what; };

static std::vector<Region> weight_regions(int T, int k0, int KS) {
    const int NBLK = KS / 32;                    // 32-value sub-blocks per k-step
    std::vector<Region> r;
    if (T == 0) {                                // q8_0: NBLK x 34 B, read as dwords
        const long p = (long) (k0 >> 5) * (long) sizeof(block_q8_0);
        r.push_back({p, ((34L * NBLK + 3) / 4) * 4, 4, true, "(34*NBLK+3)/4 dwords"});
    } else if (T == 1) {                         // q5_1: NBLK x 24 B, read whole as uint4
        const long p = (long) (k0 >> 5) * (long) sizeof(block_q5_1);
        r.push_back({p, (3L * NBLK / 2) * 16, 16, true, "3*NBLK/2 uint4"});
    } else {                                     // q4_K, q5_K
        const long blk = k0 >> 8;
        const long s0  = (k0 >> 5) & 7;
        const long base = blk * (T == 2 ? (long) sizeof(block_q4_K) : (long) sizeof(block_q5_K));
        const long qs = T == 2 ? (long) offsetof(block_q4_K, qs) : (long) offsetof(block_q5_K, qs);
        r.push_back({base, 16, 16, false, "dm + scales, uint4"});
        r.push_back({base + qs + 32 * (s0 >> 1), (long) NBLK * 16, 16, true, "NBLK x uint4 of qs"});
        // qh carries one bit per sub-block in each byte, so every k-step reads all 32 B of it.
        if (T == 3) r.push_back({base + (long) offsetof(block_q5_K, qh), 32, 16, true, "2 x uint4 of qh"});
    }
    return r;
}

// What a k-step must read of one row, from the type layout alone, for the exact regions to match.
// For a K-quant that is not KS/256 of a super-block: a step reads the qs bytes of the sub-blocks it
// covers (4 bits per value, so KS/2 bytes) plus, for q5_K, all 32 B of qh, whose bytes each carry a
// bit for every sub-block of the super-block. The 16 B dm+scales load is not counted here because it
// re-reads a header several steps share - it is marked inexact above for that reason.
static long step_bytes(int T, int KS) {
    const long nblk = KS / 32;
    if (T == 0) return nblk * (long) sizeof(block_q8_0);
    if (T == 1) return nblk * (long) sizeof(block_q5_1);
    if (T == 2) return nblk * 16;          // 8 nibbles per 16 B
    return nblk * 16 + 32;                 // qs of this step, then all of qh
}

static long row_size(int T, long k) {
    switch (T) {
        case 0: return k / QK8_0 * (long) sizeof(block_q8_0);
        case 1: return k / QK5_1 * (long) sizeof(block_q5_1);
        case 2: return k / QK_K  * (long) sizeof(block_q4_K);
        default: return k / QK_K * (long) sizeof(block_q5_K);
    }
}

static void check_weights(int T, long k, int KS) {
    // The launcher refuses a K-quant whose row is not a whole number of super-blocks (its nb[1]
    // guard), so a k that is not a multiple of 256 never reaches the staging.
    if (T >= 2 && k % QK_K != 0) {
        printf("weights T=%d k=%-4ld KS=%d: unreachable, k is not a whole number of super-blocks\n", T, k, KS);
        return;
    }
    if (KS % 64 != 0) {
        printf("weights T=%d k=%-4ld KS=%d: not readable, KS must be a multiple of 64\n", T, k, KS);
        return;
    }
    const long rs = row_size(T, k);
    long total = 0;
    for (int k0 = 0; k0 < k; k0 += KS) {
        std::vector<Region> reg = weight_regions(T, k0, KS);
        long exact = 0;
        for (size_t i = 0; i < reg.size(); ++i) {
            const Region & g = reg[i];
            CHECK(g.off >= 0 && g.off + g.len <= rs,
                  "T=%d k0=%d: %s ends at %ld of a %ld B row", T, k0, g.what, g.off + g.len, rs);
            CHECK(g.off % g.width == 0,
                  "T=%d k0=%d: %s starts at %ld, not %d B aligned", T, k0, g.what, g.off, g.width);
            // Region sizes here are all multiples of the width, so the access never straddles.
            CHECK(g.len % g.width == 0,
                  "T=%d k0=%d: %s is %ld B, not a whole number of %d B accesses", T, k0, g.what, g.len, g.width);
            if (g.exact) exact += g.len;
            for (size_t j = i + 1; j < reg.size(); ++j) {
                const Region & h = reg[j];
                CHECK(g.off + g.len <= h.off || h.off + h.len <= g.off,
                      "T=%d k0=%d: %s and %s overlap", T, k0, g.what, h.what);
            }
        }
        // The parts whose length is the k-step's own must add up to exactly one k-step of the type:
        // that is what makes a shorter read as wrong as a longer one.
        CHECK(exact == step_bytes(T, KS),
              "T=%d k0=%d: exact regions carry %ld B of a %d-value step, layout says %ld",
              T, k0, exact, KS, step_bytes(T, KS));
        total += exact;
    }
    printf("weights T=%d k=%-4ld KS=%d: row %5ld B, %3ld k-steps, %ld B of values per step "
           "(widest access %d B)\n", T, k, KS, rs, k / KS, total / (k / KS), T == 0 ? 4 : 16);
}

int main() {
    printf("moe_f16 staging, block layouts read from ggml-common.h:\n");
    printf("  q8_0 %2zu B, q5_1 %2zu B, q4_K %3zu B {dm 0, scales %zu, qs %zu}, "
           "q5_K %3zu B {dm 0, scales %zu, qh %zu, qs %zu}\n",
           sizeof(block_q8_0), sizeof(block_q5_1), sizeof(block_q4_K),
           offsetof(block_q4_K, scales), offsetof(block_q4_K, qs), sizeof(block_q5_K),
           offsetof(block_q5_K, scales), offsetof(block_q5_K, qh), offsetof(block_q5_K, qs));

    for (int KS : { 128, 64, 32 }) {
        for (int BN : { 80, 64, 48, 32, 16 }) {
            check_act(KS, BN);
        }
    }
    for (int KS : { 128, 64 }) {
        for (int T = 0; T < 4; ++T) {
            for (long k : { 2560L, 640L }) {
                check_weights(T, k, KS);
            }
        }
    }
    // The tree's own KS has to agree with the constant this probe was built for.
    for (int T = 0; T < 4; ++T) {
        check_weights(T, 2560, KS_TREE);
    }

    printf(n_fail == 0 ? "PASS\n" : "%d FAILURES\n", n_fail);
    return n_fail == 0 ? 0 : 1;
}

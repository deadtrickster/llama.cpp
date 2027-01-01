#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "hip-aql-chain.cuh"
#include "mmvq.cuh"
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

// RDNA3.5: warps per block for matrices with few rows and a long K
static constexpr int     MMVQ_RDNA3_5_WIDE_NWARPS   = 4;
static constexpr int64_t MMVQ_RDNA3_5_WIDE_MAX_ROWS = 1024;

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// GGML_HIP_MMQ_MOE_ROWS (RDNA3/3.5, 0 = unset): keep MUL_MAT_ID on MVQ up to N rows instead of the
// tuned single-token-row cap. An MTP verify window runs 1+n_draft rows whose experts overlap, so one
// weight read amortizes over all of them - the shape Strata's multi-column RDNA GEMV is built for.
static int ggml_cuda_mmq_moe_rows() {
    static const int moe_rows = []() {
        const char * env = getenv("GGML_HIP_MMQ_MOE_ROWS");
        return env == nullptr ? 0 : atoi(env);
    }();
    return moe_rows;
}

// GGML_HIP_RDNA_KQ=1 routes multi-row MUL_MAT_ID (MoE) to the ported Strata RDNA kernel
// (see the rdna_kq_moe_kernel comment below) for Q4_K/Q5_K on RDNA3/3.5.
static bool ggml_cuda_rdna_kq() {
    static const bool on = []() {
#if defined(__HIP_PLATFORM_AMD__)
        const char * env = getenv("GGML_HIP_RDNA_KQ");
        return env != nullptr && atoi(env) != 0;
#else
        return false;
#endif
    }();
    return on;
}

// GGML_HIP_MOE_GROUPED=1: a MUL_MAT_ID of GGML_HIP_MOE_GROUPED_MIN_COLS (5) to 8 token rows runs as
// one block row per distinct expert, so an expert's weights are read once for all tokens routed
// to it. Below that the per-pair kernel is as fast (the shared experts hit the cache). RDNA3/3.5
// only; GGML_HIP_RDNA_KQ keeps Q4_K/Q5_K when both are set.
static int ggml_cuda_moe_grouped_min_cols() {
    static const int n = []() {
        const char * env = getenv("GGML_HIP_MOE_GROUPED_MIN_COLS");
        return env != nullptr ? atoi(env) : 5;
    }();
    return n;
}

// [moe-grouped] GGML_CUDA_MOE_GROUPED=1 (NVIDIA): a MUL_MAT_ID of GGML_CUDA_MOE_GROUPED_MIN_COLS (default 2) to
// GGML_CUDA_MOE_GROUPED_MAX_COLS (default 16) token rows runs the grouped kernel: each distinct expert's weights are
// read once for every token routed to it. Above the per-pair MMVQ batch limit it replaces MMQ.
static bool ggml_cuda_moe_grouped_nv() {
    static const bool on = []() {
#if defined(__HIP_PLATFORM_AMD__) || defined(GGML_USE_MUSA)
        return false;
#else
        const char * env = getenv("GGML_CUDA_MOE_GROUPED");
        return env != nullptr && atoi(env) != 0;
#endif
    }();
    return on;
}

static int ggml_cuda_moe_grouped_nv_min_cols() {
    static const int n = []() {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED_MIN_COLS");
        return env != nullptr ? atoi(env) : 2;
    }();
    return n;
}

int ggml_cuda_moe_grouped_nv_max_cols() {
    static const int n = []() {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED_MAX_COLS");
        const int v = env != nullptr ? atoi(env) : 16;
        return v < 1 ? 1 : (v > MOE_GROUPED_MAX_COLS ? MOE_GROUPED_MAX_COLS : v);
    }();
    return ggml_cuda_moe_grouped_nv() ? n : 0;
}

bool ggml_cuda_moe_grouped_fuse_ok(const ggml_tensor * up) {
    static const bool on = []() {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED_FUSE");
        return env != nullptr && atoi(env) != 0;
    }();
    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = up->src[1];
    const ggml_tensor * ids  = up->src[2];
    // the conditions under which ggml_cuda_mul_mat_id sends an unfused MUL_MAT_ID to the grouped kernel
    return on && up->op == GGML_OP_MUL_MAT_ID && ggml_is_quantized(src0->type) && src0->type != GGML_TYPE_NVFP4 &&
        src1->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && up->ne[2] <= ggml_cuda_moe_grouped_nv_max_cols() &&
        up->ne[2] >= ggml_cuda_moe_grouped_nv_min_cols() && ids->ne[0]*up->ne[2] <= 256 && src0->ne[1] % 4 == 0 &&
        src0->ne[2] <= 8192;
}

static bool ggml_cuda_moe_grouped() {
    static const bool on = []() {
#if defined(__HIP_PLATFORM_AMD__)
        const char * env = getenv("GGML_HIP_MOE_GROUPED");
        return env != nullptr && atoi(env) != 0;
#else
        return false;
#endif
    }();
    return on;
}

// Diagnostic knob for the acceptance experiment: only route MUL_MAT_ID columns >= this many
// token rows through the port. 1 = every drafted/verify batch (default), 5 = verify only, so
// the drafts stay on the fork kernel and draft/verify kernel consistency can be switched off.
static int ggml_cuda_rdna_kq_min_cols() {
    static const int n = []() {
#if defined(__HIP_PLATFORM_AMD__)
        const char * env = getenv("GGML_HIP_RDNA_KQ_MIN_COLS");
        return env != nullptr ? atoi(env) : 1;
#else
        return 1;
#endif
    }();
    return n;
}

// Upper bound of the same diagnostic: with GGML_HIP_RDNA_KQ_MIN_COLS=1 and
// GGML_HIP_RDNA_KQ_MAX_COLS=4 the drafted (1/4-row) batches port and the 5-row verify pass
// stays on the fork kernel - the mirror image of the default knob.
static int ggml_cuda_rdna_kq_max_cols() {
    static const int n = []() {
#if defined(__HIP_PLATFORM_AMD__)
        const char * env = getenv("GGML_HIP_RDNA_KQ_MAX_COLS");
        return env != nullptr ? atoi(env) : 8;
#else
        return 8;
#endif
    }();
    return n;
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            const int moe_rows = ggml_cuda_mmq_moe_rows();
            if (moe_rows > 0) {
                return moe_rows < MMVQ_MAX_BATCH_SIZE ? moe_rows : MMVQ_MAX_BATCH_SIZE;
            }
            // the ported Strata RDNA multi-column MoE kernel covers these types up to 8 token
            // columns; raising the cap further is a prefill regression (MVQ moe beats MMQ
            // only for tiny batches, see MUL_MAT_ID/q4_K/t2048: 6.6 -> 10.0 ms)
            if (ggml_cuda_rdna_kq() &&
                (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
                return 8;
            }
            if (ggml_cuda_moe_grouped()) {
                return MMVQ_MAX_BATCH_SIZE;
            }
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// One-shot dispatch proof for GGML_HIP_MMQ_MOE_ROWS: log the first MVQ MUL_MAT_ID the tuned
// single-token-row table would have handed to MMQ.
void ggml_cuda_mmvq_mmid_log_once(ggml_type type, int64_t nrows, int64_t n_experts, int cc) {
    const int moe_rows = ggml_cuda_mmq_moe_rows();
    if (moe_rows <= 0 || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) ||
        nrows <= get_mmvq_mmid_max_batch_rdna3(type)) {
        return;
    }
    static bool logged = false;
    if (logged) {
        return;
    }
    logged = true;
    GGML_LOG_INFO("%s: MUL_MAT_ID %s x %lld tokens x %lld experts on MVQ (GGML_HIP_MMQ_MOE_ROWS=%d)\n",
                 __func__, ggml_type_name(type), (long long) nrows, (long long) n_experts, moe_rows);
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // GGML_CUDA_MMVQ_MAX_BATCH=N: override the batch cap for every arch and type (0 = force the MMQ tile kernel
    // for dense matmuls). The MVQ kernel decodes the weights per column; qwen4's Q8_0 trunk GEMV at ncols 3
    // runs at ~156 GB/s effective against 640, so whether MMQ beats it here is an A/B.
    {
        static const int cap = [] {
            const char * e = getenv("GGML_CUDA_MMVQ_MAX_BATCH");
            return e != nullptr ? atoi(e) : -1;
        }();
        if (cap >= 0) {
            return ne11 <= cap;
        }
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    // GGML_HIP_MMQ_MOE_ROWS can raise the runtime cap above the tuned table, so this kernel must be
    // launchable with MMVQ_MAX_BATCH_SIZE warps even where the default cap is lower.
    return MMVQ_MAX_BATCH_SIZE;
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false, bool one_warp = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        // ncols_dst 2-4: one warp a block leaves a small-M shape (m = 260, 512) with 8 warps a CU, which cannot
        // hide the weight read's latency (the 1-stream verify's 512x2048 runs at 160 GB/s). one_warp keeps the
        // single warp for the split-K launches (their partial sums stay in the old order) and for the shapes
        // whose isolated time regressed with two warps.
        if (ncols_dst >= 2 && ncols_dst <= 4 && !one_warp) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 2;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    // the host check sets halve_iters for RDNA3.5 only, see should_halve_iters
    if (table_id == MMVQ_PARAMETERS_RDNA3_5 && ncols_dst == 1 && !small_k && halve_iters) {
        return MMVQ_RDNA3_5_WIDE_NWARPS;
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4 && small_k && ncols_dst >= 2 && ncols_dst <= 4) {
        // the dispatch sets small_k at ncols 2-4 for a short row with many rows (2048x512): one warp
        // per block otherwise, and 4 rows a block turns 2048 blocks into 512
        return 4;
    }
    return 1;
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// split_k: blockIdx.z indexes a K slice of split_len x-blocks instead of a sample; every block writes
// its partial sums to slab blockIdx.z of a [nsplit][nchannels][ncols_dst][nrows] workspace (the dst
// strides describe that workspace) and mul_mat_vec_q_split_k_reduce sums the slabs in a fixed order.
// Used when the output is too narrow to fill the GPU: a 16384 -> 24 projection is 12 blocks.
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k, bool halve_iters, bool split_k, bool one_warp = false, typename... group_t>
static __device__ __forceinline__ void mul_mat_vec_q_body(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t split_len, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && (has_fusion || split_k)), "MMVQ groups take one mmvq_group_args, no fusion and no split_k");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)
    // groups only run with Volta+ device code other than cc 12.1 (ggml_cuda_mul_mat_vec_q_group_supported), so the other archs get a stub
    if constexpr (is_group) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    GGML_CUDA_LA_PUBLISH(fusion);

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, split_k || one_warp);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst                = args.dst[m];
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
              int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;

    // [lm-head-2stage] a block computes rows of a listed row group at the position the full launch would give them,
    // so each written row is bit-identical to the unlisted kernel's
    if (fusion.row_groups != nullptr) {
        const int per_group = fusion.row_group_rows / rows_per_cuda_block;
        const int g         = blockIdx.x / per_group;
        if (g >= fusion.row_groups[0]) {
            return;
        }
        row0 = fusion.row_groups[1 + g]*(int) fusion.row_group_rows + (blockIdx.x - g*per_group)*rows_per_cuda_block;
    }
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // rows past the end of a group matrix read its last row, their results are not written
    int row_offset[rows_per_cuda_block];
    if constexpr (is_group) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        }
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    // with split_k the z index is the K slice: it selects the partial slab, never a sample of x or y
    const uint32_t sample_x    = split_k ? 0 : fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = split_k ? 0 : sample_dst;

    int kbx_begin = 0;
    int kbx_end   = blocks_per_row_x;
    if constexpr (split_k) {
        kbx_begin = blockIdx.z*split_len;
        kbx_end   = min(kbx_begin + (int) split_len, blocks_per_row_x);
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = kbx_begin + tid / (qi/vdr); kbx < kbx_end; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + i*stride_row_x) + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                for (int l = 0; l < nwarps-1; ++l) {
                    tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                        }
                    }
                }

                tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
    if constexpr (!split_k) {
        GGML_UNUSED(split_len);
    }
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool split_k = false, bool one_warp = false, typename... group_t>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters, split_k || one_warp)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const uint32_t split_len, group_t... group) {
    mul_mat_vec_q_body<type, ncols_dst, has_fusion, small_k, halve_iters, split_k, one_warp, group_t...>(
        vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y,
        stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
        stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, split_len, group...);
}

// sums the split_k partial slabs, one thread per output element, slabs in index order so the
// result does not depend on scheduling
static __global__ void mul_mat_vec_q_split_k_reduce(
        const float * GGML_CUDA_RESTRICT partial, void * GGML_CUDA_RESTRICT dst, const ggml_type type_dst,
        const uint32_t nsplit, const uint32_t nrows, const uint32_t ncols_dst, const uint32_t nchannels,
        const uint32_t stride_col_dst, const uint32_t stride_channel_dst) {
    // launched with PDL right behind the split kernel: wait for its slabs before reading them
    ggml_cuda_pdl_sync();

    const uint32_t n   = nchannels*ncols_dst*nrows;
    const uint32_t idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float sum = 0.0f;
    for (uint32_t s = 0; s < nsplit; ++s) {
        sum += partial[s*n + idx];
    }

    const uint32_t row = idx % nrows;
    const uint32_t col = (idx / nrows) % ncols_dst;
    const uint32_t ch  = idx / (nrows*ncols_dst);

    const size_t off = ch*stride_channel_dst + col*stride_col_dst + row;
    switch (type_dst) {
        case GGML_TYPE_F32:
            ((float *) dst)[off] = sum;
            break;
        case GGML_TYPE_BF16:
            ((nv_bfloat16 *) dst)[off] = ggml_cuda_cast<nv_bfloat16>(sum);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }
}

static bool mmvq_split_k_disabled() {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_MMVQ_SPLIT_K") != nullptr;
    return disabled;
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
static __device__ __forceinline__ void mul_mat_vec_q_moe_body(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    GGML_CUDA_LA_PUBLISH(fusion);

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const ggml_aql_chain_rec aql_rec = ggml_aql_chain_rec{}) {
    ggml_aql_chain_wait(aql_rec);
    mul_mat_vec_q_moe_body<type, c_rows_per_block, has_fusion, type_dst>(
        vx_ptr, vy_ptr, ids_ptr, fusion, dst_ptr, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
        stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
    ggml_aql_chain_done(aql_rec);
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false,
        const bool one_warp = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, one_warp);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, bool one_warp = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream, const uint32_t nrows_x, ggml_cuda_pool * pool) {

    const bool has_fusion = mmvq_has_fusion(fusion);

    // [lm-head-2stage] one launch over the listed row groups, the count is on the device
    if (fusion.row_groups != nullptr) {
        GGML_ASSERT(!has_fusion && ids == nullptr && block_nums.y == 1 && block_nums.z == 1);
        const int rpb = calc_rows_per_block(type, c_ncols_dst, get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc),
                small_k, (int) block_dims.y);
        GGML_ASSERT(fusion.row_group_rows % rpb == 0 && nrows_x % fusion.row_group_rows == 0);
        const int  cap = (int) std::min<uint32_t>(fusion.row_groups_cap, nrows_x / fusion.row_group_rows);
        const dim3 block_nums_rows((unsigned) (cap*(fusion.row_group_rows/rpb)), 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums_rows, block_dims, nbytes_shared, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, one_warp>, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, 0);
        return;
    }

    // narrow output, long K: split K across blocks so the launch covers the GPU.
    // plain MUL_MAT only (no ids, no fusion, one sample) - those paths write dst directly.
    if (!has_fusion && ids == nullptr && pool != nullptr && block_nums.z == 1 && !mmvq_split_k_disabled()) {
        const int device = ggml_cuda_get_device();
        const int nsm    = ggml_cuda_info().devices[device].nsm;

        constexpr int qk  = ggml_cuda_type_traits<type>::qk;
        constexpr int qi  = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr = get_vdr_mmvq(type);
        // block_dims.y is the nwarps this launch was sized with, block_dims.x its warp size. The split-K
        // kernel keeps the single-warp block: its slabs keep the pre-two-warp partial-sum order.
        const int nwarps          = calc_nwarps(type, c_ncols_dst, get_device_table_id(ggml_cuda_info().devices[device].cc), small_k, halve_iters, true);
        const dim3 block_dims_split_1w(block_dims.x, nwarps, 1);
        const int blocks_per_iter = vdr * nwarps*block_dims.x / qi;

        const int blocks_per_row_x = ncols_x / qk;
        const int nblocks          = block_nums.x*block_nums.y;
        const int iters            = (blocks_per_row_x + blocks_per_iter - 1) / blocks_per_iter;

        // worth it once the launch covers under half the SMs and the K loop has iterations to hand out
        if (nblocks < nsm/2 && iters >= 2) {
            const int want      = (2*nsm + nblocks - 1) / nblocks;
            const int nsplit0   = std::min(want, iters);
            const int split_len = ((iters + nsplit0 - 1) / nsplit0) * blocks_per_iter;
            const int nsplit    = (blocks_per_row_x + split_len - 1) / split_len;

            if (nsplit >= 2) {
                const uint32_t nchannels = block_nums.y;
                const size_t   slab      = (size_t) nchannels*c_ncols_dst*nrows_x;

                ggml_cuda_pool_alloc<float> partial(*pool, slab*nsplit);

                const dim3 block_nums_split(block_nums.x, block_nums.y, nsplit);
                const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums_split, block_dims_split_1w, nbytes_shared, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, true>, launch_params,
                    vx, vy, ids, fusion, partial.get(), GGML_TYPE_F32, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y,
                    /*stride_col_dst     =*/ nrows_x,
                    channel_ratio, stride_channel_x, stride_channel_y,
                    /*stride_channel_dst =*/ (uint32_t) (c_ncols_dst*nrows_x),
                    sample_ratio, stride_sample_x, stride_sample_y,
                    /*stride_sample_dst  =*/ (uint32_t) slab,
                    ids_stride, (uint32_t) split_len);

                const uint32_t n = (uint32_t) slab;
                const dim3 red_nums((n + 255) / 256), red_dims(256);
                const ggml_cuda_kernel_launch_params red_params = ggml_cuda_kernel_launch_params(red_nums, red_dims, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q_split_k_reduce, red_params,
                    (const float *) partial.get(), dst, type_dst, (uint32_t) nsplit, nrows_x, (uint32_t) c_ncols_dst, nchannels,
                    stride_col_dst, stride_channel_dst);
                return;
            }
        }
    }

    if (has_fusion) {
        // past one column only the gate is fused (see ggml_cuda_mul_mat_vec_q)
        GGML_ASSERT(c_ncols_dst == 1 || (fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                                         fusion.x_scale == nullptr && fusion.gate_scale == nullptr));
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, false, one_warp>, launch_params,
             vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
             channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
             sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, 0);
        return;
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, false, one_warp>, launch_params,
        vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, 0);
}

#if defined(__HIP_PLATFORM_AMD__)
// ----------------------------------------------------------------------------
// Ported from Strata (MIT, (c) 2026 Niko1221 and the Strata contributors) commit
// 3f72fa282604d2405e00a73c928c5076bc0c0df0, src/strata/engine/src/kernels/cuda/rdna_mmvq.cu:164
// (rdna_kq_kernel) and its dispatch at :259. One Wave32 per weight row, NC token columns
// accumulated per weight read, DPP reduction. Re-bucketed for the fork's MUL_MAT_ID: a prep
// kernel groups the (expert, token) pairs by expert so one launch per MUL_MAT_ID keeps the
// expert's weights in registers across the tokens routed to it, and the fork's gate-GLU
// epilogue replaces Strata's separate swiglu pass. Q4_K/Q5_K only.
// ----------------------------------------------------------------------------
__device__ __forceinline__ float kq_wsum32(float v) {
#define KQ_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += KQ_DPP(v, 0x161);
    v += KQ_DPP(v, 0x162);
    v += KQ_DPP(v, 0x164);
    v += KQ_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef KQ_DPP
    return v;
}

__device__ __forceinline__ uint32_t kq_ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int kq_dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int kq_dot2(int w0, int w1, const int* q, int acc) {
    acc = kq_dot4_s8(w0, q[0], acc);
    return kq_dot4_s8(w1, q[1], acc);
}

// Buckets the MUL_MAT_ID (expert, token) pairs by expert: used_expert/pair_base form a CSR and
// pair_y/pair_dst carry each pair's activation offset (q8_1 blocks) and dst offset (floats).
__global__ void moe_kq_prep(
    const int32_t* __restrict__ ids, const int nch_dst, const int ncols_dst, const int ids_stride,
    const int nch_y, const uint32_t stride_ch_y, const uint32_t stride_col_y,
    const uint32_t stride_ch_dst, const uint32_t stride_col_dst,
    int* __restrict__ n_used, int* __restrict__ used_expert,
    int* __restrict__ pair_base, int* __restrict__ pair_y, int* __restrict__ pair_dst,
    int* __restrict__ tmp /* 2*P: counts then cursor */) {
    if (threadIdx.x != 0) {
        return;
    }
    const int P = nch_dst * ncols_dst;
    int* counts = tmp;
    int* cursor = tmp + P;
    int nu = 0;
    for (int p = 0; p < P; ++p) {
        const int e = ids[(p % nch_dst) + (p / nch_dst) * ids_stride];
        if (e < 0) {
            continue;
        }
        int u = 0;
        while (u < nu && used_expert[u] != e) ++u;
        if (u == nu) {
            used_expert[nu] = e;
            counts[nu] = 0;
            ++nu;
        }
        ++counts[u];
    }
    int base = 0;
    for (int u = 0; u < nu; ++u) {
        pair_base[u] = base;
        cursor[u] = base;
        base += counts[u];
    }
    pair_base[nu] = base;
    for (int ch = 0; ch < nch_dst; ++ch) {
        for (int t = 0; t < ncols_dst; ++t) {
            const int e = ids[ch + t * ids_stride];
            if (e < 0) {
                continue;
            }
            int u = 0;
            while (u < nu && used_expert[u] != e) ++u;
            const int pos = cursor[u]++;
            pair_y[pos] = (ch % nch_y) * (int) stride_ch_y + t * (int) stride_col_y;
            pair_dst[pos] = ch * (int) stride_ch_dst + t * (int) stride_col_dst;
        }
    }
    *n_used = nu;
}

// A skipped MUL_MAT_ID slot (negative id) writes zeros into its rows, as the reference
// mul_mat_vec_q_moe kernel does; moe_kq_prep leaves those slots out of the buckets.
__global__ void moe_kq_zero_skipped(
    const int32_t* __restrict__ ids, const int nch_dst, const int ids_stride,
    const uint32_t stride_channel_dst, const uint32_t stride_col_dst, const uint32_t nrows_x,
    float* __restrict__ dst) {
    const int p  = blockIdx.y;
    const int ch = p % nch_dst;
    const int t  = p / nch_dst;
    if (ids[ch + t * ids_stride] >= 0) {
        return;
    }
    const size_t base = (size_t) ch * stride_channel_dst + (size_t) t * stride_col_dst;
    for (uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; row < nrows_x; row += gridDim.x * blockDim.x) {
        dst[base + row] = 0.0f;
    }
}

template <ggml_type type, bool has_fusion, int NC_MAX = 8>
__global__ void __launch_bounds__(256) rdna_kq_moe_kernel(
    const void* __restrict__ vx, const void* __restrict__ vy,
    const int* __restrict__ n_used, const int* __restrict__ used_expert,
    const int* __restrict__ pair_base, const int* __restrict__ pair_y, const int* __restrict__ pair_dst,
    float* __restrict__ dst,
    const uint32_t ncols_x, const uint32_t nrows_x,
    const uint32_t stride_channel_x, const uint32_t stride_row_x,
    const ggml_cuda_mm_fusion_args_device fusion) {
    constexpr int B = (type == GGML_TYPE_Q4_K) ? 144 : 176;
    GGML_CUDA_LA_PUBLISH(fusion);
    const int u = blockIdx.y;
    if (u >= *n_used) {
        return;
    }
    const int e   = used_expert[u];
    const int cnt = pair_base[u + 1] - pair_base[u];
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= (int) nrows_x) {
        return;
    }
    const int nsb = ncols_x / 256;
    const int j  = lane >> 2, l0 = (lane & 3) * 8;
    const uint8_t* w  = (const uint8_t*) vx + ((size_t) e * stride_channel_x + (size_t) row * stride_row_x) * B;
    const uint8_t* wg = (has_fusion && fusion.gate != nullptr)
        ? (const uint8_t*) fusion.gate + ((size_t) e * stride_channel_x + (size_t) row * stride_row_x) * B
        : nullptr;
    const uint8_t* yb = (const uint8_t*) vy;
    float acc[NC_MAX];
    float gacc[NC_MAX];
#pragma unroll
    for (int c = 0; c < NC_MAX; ++c) {
        acc[c] = 0.0f;
        gacc[c] = 0.0f;
    }
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = w + (size_t) sb * B;
        const int qo = (type == GGML_TYPE_Q4_K ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
        uint32_t v0 = (kq_ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (kq_ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
        if constexpr (type == GGML_TYPE_Q5_K) {
            v0 |= ((kq_ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
            v1 |= ((kq_ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
        }
        const int w0 = (int) v0, w1 = (int) v1;
        const uint32_t s0 = kq_ld32u(b + 4), s1 = kq_ld32u(b + 8), s2 = kq_ld32u(b + 12);
        auto sb8 = [&](int k) -> int {
            const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
            return (int) ((wd >> (8 * (k & 3))) & 0xffu);
        };
        int sc, m;
        if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
        else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(b));
        const float f1 = dm.x * (float) sc;
        const float f2 = dm.y * (float) m;

        int gw0 = 0, gw1 = 0;
        float gf1 = 0.0f, gf2 = 0.0f;
        if (wg) {
            const uint8_t* bg = wg + (size_t) sb * B;
            uint32_t g0 = (kq_ld32u(bg + qo) >> ns) & 0x0f0f0f0fu, g1_ = (kq_ld32u(bg + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (type == GGML_TYPE_Q5_K) {
                g0 |= ((kq_ld32u(bg + 16 + l0) >> j) & 0x01010101u) << 4;
                g1_ |= ((kq_ld32u(bg + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            gw0 = (int) g0;
            gw1 = (int) g1_;
            const uint32_t gs0 = kq_ld32u(bg + 4), gs1 = kq_ld32u(bg + 8), gs2 = kq_ld32u(bg + 12);
            auto gsb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? gs0 : (k < 8 ? gs1 : gs2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int gsc, gm;
            if (j < 4) { gsc = gsb8(j) & 63; gm = gsb8(j + 4) & 63; }
            else { gsc = (gsb8(j + 4) & 0xF) | ((gsb8(j - 4) >> 6) << 4); gm = (gsb8(j + 4) >> 4) | ((gsb8(j) >> 6) << 4); }
            const float2 gdm = __half22float2(*reinterpret_cast<const __half2*>(bg));
            gf1 = gdm.x * (float) gsc;
            gf2 = gdm.y * (float) gm;
        }

#pragma unroll
        for (int c = 0; c < NC_MAX; ++c) {
            if (c >= cnt) {
                break;
            }
            // q8_1 block: half2 (d, d_s) then 32 int8; per 256-element super-block: 8 blocks
            const uint8_t* x8 = yb + ((size_t) pair_y[pair_base[u] + c] + sb * 8 + j) * 36;
            const int* q = reinterpret_cast<const int*>(x8 + 4) + (l0 >> 2);
            const float d8 = __half2float(*reinterpret_cast<const __half*>(x8));
            const int s1_ = kq_dot2(w0, w1, q, 0);
            const int s2_ = kq_dot2(0x01010101, 0x01010101, q, 0);
            acc[c] = fmaf(d8, f1 * (float) s1_ - f2 * (float) s2_, acc[c]);
            if (wg) {
                const int g1_ = kq_dot2(gw0, gw1, q, 0);
                gacc[c] = fmaf(d8, gf1 * (float) g1_ - gf2 * (float) s2_, gacc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC_MAX; ++c) {
        if (c >= cnt) {
            break;
        }
        // both reductions involve every lane: kq_wsum32 is a DPP warp reduction, so it must
        // not sit inside the lane==0 guard (doing so reduces over a warp of one active lane)
        const float v  = kq_wsum32(acc[c]);
        const float gv = wg ? kq_wsum32(gacc[c]) : 0.0f;
        if (lane == 0) {
            float result = v;
            if (wg) {
                const float gate_value = gv;
                switch (fusion.glu_op) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
            dst[(size_t) pair_dst[pair_base[u] + c] + row] = result;
        }
    }
}
#endif // __HIP_PLATFORM_AMD__

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    static const bool moe_launch_stats = getenv("GGML_CUDA_MMVQ_MOE_STATS") != nullptr;
    if (moe_launch_stats) {
        static int n_shown = 0;
        if (n_shown++ < 24) {
            fprintf(stderr, "[moe-launch] type %s ncols_dst %u ncols_x %u nrows_x %u nch %d\n",
                    ggml_type_name(type), ncols_dst, ncols_x, nrows_x, nchannels_dst);
        }
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = mmvq_has_fusion(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// One prep + one main launch per MUL_MAT_ID; returns false (fall back to the fork MoE kernel)
// for shapes the port does not cover.
template <ggml_type type>
static bool rdna_kq_moe_launch(ggml_cuda_pool & pool,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t ncols_dst, const int nchannels_dst, const int nch_y,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ids_stride, cudaStream_t stream) {
    if ((int) ncols_dst < ggml_cuda_rdna_kq_min_cols() ||
        (int) ncols_dst > ggml_cuda_rdna_kq_max_cols()) {
        return false;
    }
    if (fusion.shared_up != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr) {
        return false;
    }
    const int P = nchannels_dst * ncols_dst;
    // n_used(1) + used_expert(P) + pair_base(P+1) + pair_y(P) + pair_dst(P) + tmp(2P)
    ggml_cuda_pool_alloc<int> scr(pool, (size_t) (1 + P + (P + 1) + 4 * P));
    int * n_used      = scr.ptr;
    int * used_expert = n_used + 1;
    int * pair_base   = used_expert + P;
    int * pair_y      = pair_base + P + 1;
    int * pair_dst    = pair_y + P;
    int * tmp         = pair_dst + P;
    moe_kq_prep<<<1, 32, 0, stream>>>(ids, nchannels_dst, (int) ncols_dst, (int) ids_stride,
        nch_y, stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst,
        n_used, used_expert, pair_base, pair_y, pair_dst, tmp);
    const dim3 zero_grid((nrows_x + 255) / 256, P);
    moe_kq_zero_skipped<<<zero_grid, 256, 0, stream>>>(ids, nchannels_dst, (int) ids_stride,
        stride_channel_dst, stride_col_dst, nrows_x, dst);
    const dim3 grid((nrows_x + 7) / 8, P);
    const bool use_gate = fusion.gate != nullptr;
    if (use_gate) {
        rdna_kq_moe_kernel<type, true><<<grid, 256, 0, stream>>>(vx, vy, n_used, used_expert,
            pair_base, pair_y, pair_dst, dst, ncols_x, nrows_x, stride_channel_x, stride_row_x, fusion);
    } else {
        rdna_kq_moe_kernel<type, false><<<grid, 256, 0, stream>>>(vx, vy, n_used, used_expert,
            pair_base, pair_y, pair_dst, dst, ncols_x, nrows_x, stride_channel_x, stride_row_x, fusion);
    }
    return true;
}
#endif

// Buckets the (expert, token) pairs of a MUL_MAT_ID by expert, in parallel: info[0] = distinct experts,
// info[1] = skipped pairs (negative id), used_expert/pair_base a CSR over pair_y/pair_dst (q8_1 block
// and dst float offsets). The order inside a bucket is not fixed, every pair is computed on its own.
static constexpr int MOE_GROUPED_PREP_NT = 256;

__global__ void __launch_bounds__(MOE_GROUPED_PREP_NT) moe_grouped_prep(
        const int32_t * __restrict__ ids, const int nch_dst, const int ncols_dst, const int ids_stride,
        const int nch_y, const uint32_t stride_ch_y, const uint32_t stride_col_y,
        const uint32_t stride_ch_dst, const uint32_t stride_col_dst, const int n_experts,
        int * __restrict__ info, int * __restrict__ used_expert, int * __restrict__ pair_base,
        int * __restrict__ pair_y, int * __restrict__ pair_dst, int * __restrict__ skip_dst) {
    extern __shared__ int map[]; // n_experts: -1 unseen, -2 being claimed, else bucket
    __shared__ int nu, ns;
    __shared__ int cnt[MOE_GROUPED_PREP_NT];
    __shared__ int base[MOE_GROUPED_PREP_NT];

    const int t = threadIdx.x;
    for (int i = t; i < n_experts; i += MOE_GROUPED_PREP_NT) {
        map[i] = -1;
    }
    cnt[t] = 0;
    if (t == 0) {
        nu = 0;
        ns = 0;
    }
    __syncthreads();

    const int P  = nch_dst * ncols_dst;
    const int ch = t % nch_dst;
    const int tk = t / nch_dst;
    int e = -1;
    if (t < P) {
        e = ids[ch + tk * ids_stride];
        if (e >= n_experts) {
            e = -1;
        }
        if (e >= 0) {
            if (atomicCAS(&map[e], -1, -2) == -1) {
                const int u = atomicAdd(&nu, 1);
                used_expert[u] = e;
                atomicExch(&map[e], u);
            }
        } else {
            skip_dst[atomicAdd(&ns, 1)] = ch * (int) stride_ch_dst + tk * (int) stride_col_dst;
        }
    }
    __syncthreads();
    int u = -1, li = 0;
    if (e >= 0) {
        u  = map[e];
        li = atomicAdd(&cnt[u], 1);
    }
    __syncthreads();
    if (t == 0) {
        int b = 0;
        for (int k = 0; k < nu; ++k) {
            base[k]      = b;
            pair_base[k] = b;
            b += cnt[k];
        }
        pair_base[nu] = b;
        info[0] = nu;
        info[1] = ns;
    }
    __syncthreads();
    if (e >= 0) {
        const int pos = base[u] + li;
        pair_y[pos]   = (ch % nch_y) * (int) stride_ch_y + tk * (int) stride_col_y;
        pair_dst[pos] = ch * (int) stride_ch_dst + tk * (int) stride_col_dst;
    }
}

// One warp per c_rows_per_block weight rows of one distinct expert (blockIdx.y), dotted with every
// token column routed to that expert; the vec_dot of MMVQ, so each column's sums are those of the
// per-pair kernel. Blocks past the distinct experts zero the rows of the skipped pairs.
template <ggml_type type, int c_rows_per_block, int c_nwarps, bool has_fusion, int NC>
__launch_bounds__(c_nwarps*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int * __restrict__ info, const int * __restrict__ used_expert, const int * __restrict__ pair_base,
        const int * __restrict__ pair_y, const int * __restrict__ pair_dst, const int * __restrict__ skip_dst,
        const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_channel_x) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    GGML_CUDA_LA_PUBLISH(fusion);

    const int u  = blockIdx.y;
    const int nu = info[0];
    const int rows_per_cta = c_rows_per_block * c_nwarps;
    if (u >= nu) {
        const int k = u - nu;
        if (k < info[1]) {
            const int tid = threadIdx.y * warp_size + threadIdx.x;
            const uint32_t row = blockIdx.x * rows_per_cta + tid;
            if (tid < rows_per_cta && row < nrows_x) {
                dst[(size_t) skip_dst[k] + row] = 0.0f;
            }
        }
        return;
    }
    const int row0 = blockIdx.x * rows_per_cta + threadIdx.y * c_rows_per_block;
    if (row0 >= (int) nrows_x) {
        return;
    }
    const int e    = used_expert[u];
    const int pb0  = pair_base[u];
    const int cnt0 = pair_base[u + 1] - pb0;

    // an expert holds at most NC pairs per pass; a token that names an expert twice can take it past NC
    for (int c0 = 0; c0 < cnt0; c0 += NC) {
    const int pb  = pb0 + c0;
    const int cnt = min(NC, cnt0 - c0);

    const block_q8_1 * y = (const block_q8_1 *) vy;
    int yoff[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        yoff[c] = c < cnt ? pair_y[pb + c] : 0;
    }

    const void * vgate = has_fusion ? fusion.gate : nullptr;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    const int kbx_offset = e * stride_channel_x + row0 * stride_row_x;

    float tmp[NC][c_rows_per_block] = {{0.0f}};
    float tmp_gate[NC][c_rows_per_block] = {{0.0f}};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= cnt) {
                break;
            }
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[c][i] += vec_dot_q_cuda(vx, &y[yoff[c] + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    tmp_gate[c][i] += vec_dot_q_cuda(vgate, &y[yoff[c] + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c >= cnt) {
            break;
        }
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[c][i] = warp_reduce_sum<warp_size>(tmp[c][i]);
            if constexpr (has_fusion) {
                tmp_gate[c][i] = warp_reduce_sum<warp_size>(tmp_gate[c][i]);
            }
        }
        if (threadIdx.x < c_rows_per_block && row0 + threadIdx.x < nrows_x) {
            float result = tmp[c][threadIdx.x];
            if constexpr (has_fusion) {
                const float gate_value = tmp_gate[c][threadIdx.x];
                switch (fusion.glu_op) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, fusion.glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
            dst[(size_t) pair_dst[pb + c] + row0 + threadIdx.x] = result;
        }
    }
    }
}

// Returns false (the per-pair MoE kernel runs) for what the grouped kernel does not take.
template <ggml_type type>
static bool moe_grouped_launch(ggml_cuda_pool & pool,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t ncols_dst, const int nchannels_dst, const int nch_y,
        const int n_experts, const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ids_stride, const int warp_size, cudaStream_t stream) {
    // GGML_CUDA_MOE_GROUPED_RPB=4|8: weight rows per warp (default 2); GGML_CUDA_MOE_GROUPED_RPB_SHORTK the same for a
    // matrix of at most 16 quant blocks per row (the down projection), where a warp has few loads in flight
    static const auto rpb_of = [](const char * name) {
        const char * env = getenv(name);
        const int v = env != nullptr ? atoi(env) : 0;
        return v == 4 || v == 8 ? v : 0;
    };
    static const int rpb_all   = rpb_of("GGML_CUDA_MOE_GROUPED_RPB");
    static const int rpb_short = rpb_of("GGML_CUDA_MOE_GROUPED_RPB_SHORTK");
    // GGML_CUDA_MOE_GROUPED_NC=4|8: the widest pair pass; an expert with more pairs runs further passes
    static const int nc_cap = []() {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED_NC");
        const int v = env != nullptr ? atoi(env) : MOE_GROUPED_MAX_COLS;
        return v <= 4 ? 4 : v <= 8 ? 8 : MOE_GROUPED_MAX_COLS;
    }();
    constexpr int nwarps         = 4;
    const int  rpb_want          = rpb_short != 0 && (int) (ncols_x / ggml_blck_size(type)) <= 16 ? rpb_short : rpb_all;
    const int  rows_per_block_rt = rpb_want != 0 && nrows_x % rpb_want == 0 ? rpb_want : 2;
    const int P = nchannels_dst * (int) ncols_dst;
    if (P > MOE_GROUPED_PREP_NT || nrows_x % 2 != 0 || n_experts <= 0 ||
        (size_t) n_experts * sizeof(int) > 32768) {
        return false;
    }
    if (fusion.shared_up != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr) {
        return false;
    }
    // info(2) + used_expert(P) + pair_base(P+1) + pair_y(P) + pair_dst(P) + skip_dst(P)
    ggml_cuda_pool_alloc<int> scr(pool, (size_t) (2 + P + (P + 1) + 3 * P));
    int * info        = scr.ptr;
    int * used_expert = info + 2;
    int * pair_base   = used_expert + P;
    int * pair_y      = pair_base + P + 1;
    int * pair_dst    = pair_y + P;
    int * skip_dst    = pair_dst + P;
    moe_grouped_prep<<<1, MOE_GROUPED_PREP_NT, n_experts * sizeof(int), stream>>>(ids, nchannels_dst, (int) ncols_dst,
        (int) ids_stride, nch_y, stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, n_experts,
        info, used_expert, pair_base, pair_y, pair_dst, skip_dst);
    const dim3 block(warp_size, nwarps);
    auto run_rpb = [&](auto nc, auto rpb) {
        constexpr int NC  = decltype(nc)::value;
        constexpr int RPB = decltype(rpb)::value;
        const dim3 grid((nrows_x + RPB*nwarps - 1) / (RPB*nwarps), P);
        if (fusion.gate != nullptr) {
            mul_mat_vec_q_moe_grouped<type, RPB, nwarps, true, NC><<<grid, block, 0, stream>>>(vx, vy, info, used_expert,
                pair_base, pair_y, pair_dst, skip_dst, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_channel_x);
        } else {
            mul_mat_vec_q_moe_grouped<type, RPB, nwarps, false, NC><<<grid, block, 0, stream>>>(vx, vy, info, used_expert,
                pair_base, pair_y, pair_dst, skip_dst, fusion, dst, ncols_x, nrows_x, stride_row_x, stride_channel_x);
        }
    };
    auto run = [&](auto nc) {
        if (rows_per_block_rt == 8) {
            run_rpb(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
        } else if (rows_per_block_rt == 4) {
            run_rpb(nc, std::integral_constant<int, 4>{});
        } else {
            run_rpb(nc, std::integral_constant<int, 2>{});
        }
    };
    // most experts take one or two tokens, so a narrow pass wastes no registers; NC 16 only for a wide batch
    const int nc_need = std::min((int) ncols_dst, nc_cap);
    if (nc_need <= 4) {
        run(std::integral_constant<int, 4>{});
    } else if (nc_need <= 8) {
        run(std::integral_constant<int, 8>{});
    } else {
        run(std::integral_constant<int, MOE_GROUPED_MAX_COLS>{});
    }
    return true;
}

// A generic code object (e.g. gfx11-generic) is built with another parameter table.
// Use the wider block only if the compiled kernel allows it.
template <ggml_type type>
static bool mmvq_rdna3_5_wide_fits_kernel(const int device, const int warp_size) {
#if defined(GGML_USE_HIP)
    static int max_threads[GGML_CUDA_MAX_DEVICES] = { 0 };
    if (max_threads[device] == 0) {
        cudaFuncAttributes attr = {};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, reinterpret_cast<const void *>(&mul_mat_vec_q<type, 1, false, false, true>)));
        max_threads[device] = attr.maxThreadsPerBlock;
    }
    return max_threads[device] == MMVQ_RDNA3_5_WIDE_NWARPS * warp_size;
#else
    GGML_UNUSED_VARS(device, warp_size);
    return true;
#endif // defined(GGML_USE_HIP)
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
// nrows_total (rows x channels x samples) and device feed the RDNA3.5 wide-block choice.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const int ncols_x,
        const bool has_ids, const int64_t nrows_total, const int device) {
    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&] {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, 1, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if (std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end() ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id == MMVQ_PARAMETERS_RDNA3_5 && GGML_CUDA_CC_IS_RDNA3_5(cc)) {
            // few rows launch too few warps to keep the memory busy
            return !has_ids && nrows_total < MMVQ_RDNA3_5_WIDE_MAX_ROWS &&
                blocks_per_row_x >= MMVQ_RDNA3_5_WIDE_NWARPS * blocks_per_iter_1warp * 2 &&
                mmvq_rdna3_5_wide_fits_kernel<type>(device, warp_size);
        }
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    const bool small_k = should_use_small_k();
    return {small_k, !small_k && should_halve_iters()};
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, ggml_cuda_pool * pool) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    // [moe-grouped] NVIDIA, see ggml_cuda_moe_grouped_nv
    if (ids != nullptr && ncols_dst >= ggml_cuda_moe_grouped_nv_min_cols() && ncols_dst <= ggml_cuda_moe_grouped_nv_max_cols() &&
        type_dst == GGML_TYPE_F32 &&
        moe_grouped_launch<type>(*pool, vx, vy, ids, fusion, (float *) dst, ncols_x, nrows_x, ncols_dst,
            nchannels_dst, nchannels_y, nchannels_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride,
            ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, stream)) {
        return;
    }
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
#if defined(__HIP_PLATFORM_AMD__)
        // ported Strata multi-column MoE GEMV; one launch with device-side expert bucketing
        if (ggml_cuda_rdna_kq() &&
            (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) &&
            (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) &&
            type_dst == GGML_TYPE_F32 &&
            rdna_kq_moe_launch<type>(*pool, vx, vy, ids, fusion, (float *) dst, ncols_x, nrows_x, ncols_dst,
                nchannels_dst, (int) nchannels_y_fd.z,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride, stream)) {
            return;
        }
        if (ggml_cuda_moe_grouped() && (int) ncols_dst >= ggml_cuda_moe_grouped_min_cols() &&
            (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) &&
            type_dst == GGML_TYPE_F32 &&
            moe_grouped_launch<type>(*pool, vx, vy, ids, fusion, (float *) dst, ncols_x, nrows_x, ncols_dst,
                nchannels_dst, (int) nchannels_y_fd.z, nchannels_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst, ids_stride, warp_size, stream)) {
            return;
        }
#endif
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    // Avoid compiling a second GB10 kernel for types whose block width does not change.
    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);

    // the launches go through mul_mat_vec_q_switch_fusion, which adds the LM head row groups, split-K and the
    // gate fusion past one column to the plain launch
    const auto launch = [&](auto ncols_tag, auto small_k_tag, auto halve_iters_tag, auto one_warp_tag) {
        constexpr int  c_ncols_dst   = decltype(ncols_tag)::value;
        constexpr bool c_small_k     = decltype(small_k_tag)::value;
        constexpr bool c_halve_iters = decltype(halve_iters_tag)::value;
        constexpr bool c_one_warp    = decltype(one_warp_tag)::value;
        const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x,
            nchannels_dst + (c_ncols_dst == 1 && fusion.shared_up != nullptr), nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters, c_one_warp);
        mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters, c_one_warp>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
            stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
            stream, nrows_x, pool);
    };

    if (ncols_dst == 1) {
        const auto flags = mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, has_ids,
            (int64_t) nrows_x * nchannels_dst * nsamples_dst, device);
        using one = std::integral_constant<int, 1>;
        if (flags.first) {
            launch(one{}, std::true_type{}, std::false_type{}, std::false_type{});
        } else if (can_halve_iters && flags.second) {
            launch(one{}, std::false_type{}, std::integral_constant<bool, can_halve_iters>{}, std::false_type{});
        } else {
            launch(one{}, std::false_type{}, std::false_type{}, std::false_type{});
        }
        return;
    }

    // RDNA4 ncols 2-4 is one warp per block; a short row with many rows launches one block per row,
    // so give a block 4 rows (calc_rows_per_block) and cut the block count 4x. A row that fits one
    // K iteration (8192x256, 8 blocks) is already at the harness floor per block and regressed 2.8x
    // with 4 rows, so the row must take at least two iterations.
    constexpr int vdr_wide = get_vdr_mmvq(type);
    constexpr int qi_wide  = ggml_cuda_type_traits<type>::qi;
    const int blocks_per_row_wide  = ncols_x / ggml_cuda_type_traits<type>::qk;
    const int blocks_per_iter_wide = vdr_wide * warp_size / qi_wide;
    const bool rdna4_wide = table_id == MMVQ_PARAMETERS_RDNA4 && nrows_x >= 512 &&
        blocks_per_row_wide <= 32 && blocks_per_row_wide > blocks_per_iter_wide;

    if (rdna4_wide) {
        switch (ncols_dst) {
            case 2: launch(std::integral_constant<int, 2>{}, std::true_type{}, std::false_type{}, std::false_type{}); break;
            case 3: launch(std::integral_constant<int, 3>{}, std::true_type{}, std::false_type{}, std::false_type{}); break;
            case 4: launch(std::integral_constant<int, 4>{}, std::true_type{}, std::false_type{}, std::false_type{}); break;
            default: break;
        }
        if (ncols_dst >= 2 && ncols_dst <= 4) {
            return;
        }
    }

    // RDNA4 ncols 2-4: two warps a block (calc_nwarps) hide the row read's latency when a CU has few
    // blocks, but two shapes regressed with them in isolation and keep the single warp: a row of one K
    // iteration (8192x256: 6.91 -> 10.73 us) and a 1024-2048 row launch with a 128+-block row (2048x4096:
    // 18.92 -> 25.39).
    if (ncols_dst >= 2 && ncols_dst <= 4 && table_id == MMVQ_PARAMETERS_RDNA4) {
        const bool rdna4_two_warps = blocks_per_row_wide > blocks_per_iter_wide &&
            !(nrows_x >= 1024 && nrows_x <= 2048 && blocks_per_row_wide >= 128);
        switch (ncols_dst) {
            case 2: if (rdna4_two_warps) { launch(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{}, std::false_type{}); }
                    else               { launch(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{}, std::true_type{}); }  break;
            case 3: if (rdna4_two_warps) { launch(std::integral_constant<int, 3>{}, std::false_type{}, std::false_type{}, std::false_type{}); }
                    else               { launch(std::integral_constant<int, 3>{}, std::false_type{}, std::false_type{}, std::true_type{}); }  break;
            case 4: if (rdna4_two_warps) { launch(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{}, std::false_type{}); }
                    else               { launch(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{}, std::true_type{}); }  break;
            default: break;
        }
        return;
    }

    switch (ncols_dst) {
        case 2: launch(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 3: launch(std::integral_constant<int, 3>{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 4: launch(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 5: launch(std::integral_constant<int, 5>{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 6: launch(std::integral_constant<int, 6>{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 7: launch(std::integral_constant<int, 7>{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        case 8: launch(std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{}, std::false_type{}); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, ggml_cuda_pool * pool) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, pool);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// [TAG_Q8_1_HC_STATS] GGML_CUDA_FUSE_Q8_1_HC_STATS=1: how the q8_1 rows of a mat-vec were found, every 512 calls -
// a producer's owned buffer, the per-compute cache, or a fresh quantise
static void q8_1_hit_stat(int kind) {
    static const bool on = getenv("GGML_CUDA_FUSE_Q8_1_HC_STATS") != nullptr;
    static int64_t n = 0, owned = 0, cache = 0, quan = 0;
    owned += kind == 0;
    cache += kind == 1;
    quan  += kind == 2;
    if (on && ++n % 512 == 0) {
        fprintf(stderr, "q8_1-hits: %lld calls, owned %lld, cache %lld, quantised %lld\n",
                (long long) n, (long long) owned, (long long) cache, (long long) quan);
    }
}

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else src1 quantized into src1_q8_1
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10        = src1->ne[0];
    const int64_t ne11        = src1->ne[1];
    const int64_t ne12        = src1->ne[2];
    const int64_t ne13        = src1->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;

    // [TAG_Q8_1_CACHE] the quantized rows are row-major whatever the split into ne11/ne12/ne13, so a
    // contiguous src1 quantized once serves every mat-vec of this compute that reads the same tensor,
    // a reshape of it included. the key is the tensor itself (not just its address: the allocator
    // hands a dead tensor's address to the next one), so an in-place write through another view is
    // the only way to a stale hit, and such a graph is already ill-ordered.
    const ggml_tensor * src1_root = src1;
    while (src1_root->op == GGML_OP_RESHAPE && src1_root->view_src && src1_root->view_offs == 0) {
        src1_root = src1_root->view_src;
    }
    static const bool q8_1_cache_disabled = getenv("GGML_CUDA_DISABLE_Q8_1_CACHE") != nullptr;
    const int64_t nrows_src1   = ne11*ne12*ne13;
    const bool    src1_rowmajor = !q8_1_cache_disabled && src1->nb[0] == ts_src1 && src1->nb[1] == (size_t) ne10*ts_src1 &&
                                  src1->nb[2] == (size_t) ne11*ne10*ts_src1 && src1->nb[3] == (size_t) ne12*ne11*ne10*ts_src1;

    if (src1_rowmajor) {
        // [TAG_Q8_1_HC] a producer kernel (dsv4_hc_pre) already wrote these rows; its buffer is owned by the context
        // and outlives the per-compute cache, so a captured graph keeps reading the address it recorded
        if (const char * owned = ctx.q8_1_owned_get(src1_root, src1->data, ne10, nrows_src1, ctx.curr_stream_no)) {
            return owned;
        }
        for (const auto & e : ctx.q8_1_cache) {
            if (e.tensor == src1_root && e.data == src1->data && e.ne10 == ne10 && e.nrows == nrows_src1 && e.stream_no == ctx.curr_stream_no) {
                // [TAG_Q8_1_HC_CHK] GGML_CUDA_FUSE_Q8_1_HC_CHECK=1: diff a cache hit against the standalone quantise
                // of the same src1, byte for byte, and print the first differing block (d/s and the 32 qs bytes)
                static const bool chk = getenv("GGML_CUDA_FUSE_Q8_1_HC_CHECK") != nullptr;
                static int chk_n = 0;
                if (chk && chk_n < 6) {
                    chk_n++;
                    const size_t nb = nbytes_q8_1;
                    ggml_cuda_pool_alloc<char> ref(ctx.q8_1_pool(), nb);
                    quantize_row_q8_1_cuda(src1->data, src1->type, ref.get(), ne10, src1->nb[1] / ts_src1, src1->nb[2] / ts_src1,
                            src1->nb[3] / ts_src1, ne10_padded, ne11, ne12, ne13, stream);
                    std::vector<char> a(nb), b(nb);
                    CUDA_CHECK(cudaMemcpyAsync(a.data(), e.buf->get(), nb, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(b.data(), ref.get(),    nb, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    size_t k = 0;
                    while (k < nb && a[k] == b[k]) { k++; }
                    const size_t bs = sizeof(block_q8_1);
                    fprintf(stderr, "q8-1-hc-check %d: bytes %zu ne10 %lld nrows %lld, first diff at %zu (block %zu, off %zu of %zu) %s\n",
                            chk_n, nb, (long long) ne10, (long long) nrows_src1, k, k / bs, k % bs, bs, k == nb ? "IDENTICAL" : "DIFF");
                    if (k < nb) {
                        const block_q8_1 * xa = (const block_q8_1 *) a.data();
                        const block_q8_1 * xb = (const block_q8_1 *) b.data();
                        const size_t ib = k / bs;
                        const ggml_half2 da = xa[ib].ds, db = xb[ib].ds;
                        fprintf(stderr, "q8-1-hc-check    block %zu: hit d/s %.8g %.8g | ref d/s %.8g %.8g\n", ib,
                                (double) ggml_fp16_to_fp32(da.x), (double) ggml_fp16_to_fp32(da.y),
                                (double) ggml_fp16_to_fp32(db.x), (double) ggml_fp16_to_fp32(db.y));
                        std::string qa, qb;
                        for (int j = 0; j < QK8_1; ++j) {
                            qa += std::to_string((int) xa[ib].qs[j]) + " ";
                            qb += std::to_string((int) xb[ib].qs[j]) + " ";
                        }
                        fprintf(stderr, "q8-1-hc-check    qs hit: %s\nq8-1-hc-check    qs ref: %s\n", qa.c_str(), qb.c_str());
                    }
                }
                q8_1_hit_stat(1);
                return e.buf->get();
            }
        }
    }
    char * q8_1_dst = nullptr;
    if (src1_rowmajor) {
        ctx.q8_1_cache.push_back({src1_root, src1->data, ne10, nrows_src1, ctx.curr_stream_no,
                std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.q8_1_pool(), nbytes_q8_1)});
        q8_1_dst = ctx.q8_1_cache.back().buf->get();
    } else {
        q8_1_dst = src1_q8_1.alloc(nbytes_q8_1);
    }
    quantize_row_q8_1_cuda(src1->data, src1->type, q8_1_dst, ne10, src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
        ne10_padded, ne11, ne12, ne13, stream);
    return q8_1_dst;
}

// Grouped MMVQ is used on NVIDIA GPUs and, behind GGML_HIP_MMVQ_GROUP=1, on RDNA4
// (see ggml_cuda_mul_mat_vec_q_group_supported); MUSA does not build it
#if !defined(GGML_USE_MUSA)

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, table_id, small_k, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < args.n; ++m) {
        nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
        args.block_end[m] = nblocks;
    }

    const dim3 block_nums(nblocks, 1, 1);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, false, false, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, /*split_len =*/ 0u, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; halve_iters needs the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, /*has_ids =*/ false, /*nrows_total =*/ 0, device).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
}

// whether mul_mat_vec_q_switch_fusion would split K for this plain 2D MUL_MAT (same decision, same launch geometry)
template <ggml_type type>
static bool mmvq_split_k_would_run(const int64_t ncols_x, const int64_t nrows_x, const int ncols_dst, const int device) {
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const int                     nsm       = ggml_cuda_info().devices[device].nsm;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);
    bool small_k = false;
    bool halve   = false;
    if (ncols_dst == 1) {
        const auto flags = mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, (int) ncols_x, false, nrows_x, device);
        small_k = flags.first;
        halve   = can_halve_iters && flags.second;
    }
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int nwarps           = calc_nwarps(type, ncols_dst, table_id, small_k, halve, true);
    const int rpb              = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int blocks_per_iter  = vdr * nwarps*warp_size / qi;
    const int blocks_per_row_x = (int) (ncols_x / qk);
    const int64_t nblocks      = (nrows_x + rpb - 1) / rpb;
    const int iters            = (blocks_per_row_x + blocks_per_iter - 1) / blocks_per_iter;
    if (nblocks >= nsm/2 || iters < 2) {
        return false;
    }
    const int want      = (int) ((2*nsm + nblocks - 1) / nblocks);
    const int nsplit0   = std::min(want, iters);
    const int split_len = ((iters + nsplit0 - 1) / nsplit0) * blocks_per_iter;
    return (blocks_per_row_x + split_len - 1) / split_len >= 2;
}

bool ggml_cuda_mul_mat_vec_q_group_keeps_split_k(const ggml_tensor * node, const int device) {
    if (mmvq_split_k_disabled()) {
        return false;
    }
    const ggml_tensor * src0 = node->src[0];
    bool split = false;
    mul_mat_vec_q_group_switch_type(src0->type, [&](auto type_tag) {
        split = mmvq_split_k_would_run<decltype(type_tag)::value>(src0->ne[0], src0->ne[1], (int) node->src[1]->ne[1], device);
    });
    return split;
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    // how many mat-vecs the groups actually take, and how wide: every 512 groups one line
    static int64_t grp_n = 0, grp_members = 0;
    grp_n++;
    grp_members += n;
    if (grp_n % 512 == 0) {
        GGML_LOG_WARN("mmvq-group: %lld groups, %.2f mat-vecs a group, last n %d rows %lld\n",
                (long long) grp_n, (double) grp_members / (double) grp_n, n, (long long) dsts[0]->src[1]->ne[1]);
    }

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

#else // !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("MMVQ groups are not supported on MUSA");
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

bool ggml_cuda_mul_mat_vec_q_group_keeps_split_k(const ggml_tensor * node, const int device) {
    GGML_UNUSED_VARS(node, device);
    return false;
}

#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= std::max(MMVQ_MAX_BATCH_SIZE, ggml_cuda_moe_grouped_nv_max_cols()));

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};
#if defined(GGML_USE_HIP)
    fusion_local.la = ctx.la_pub;
#endif

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        // past the per-pair limit only the grouped kernel takes a fused MUL_MAT_ID (GGML_CUDA_MOE_GROUPED_FUSE)
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc) || dst->ne[2] <= ggml_cuda_moe_grouped_nv_max_cols());
        GGML_ASSERT(  ids || dst->ne[1] <= MMVQ_MAX_BATCH_SIZE);
        // the kernel's bias prologue indexes per output column, which only MUL_MAT_ID's per-expert
        // biases have; a batched plain MUL_MAT fuses the gate only
        GGML_ASSERT(  ids || dst->ne[1] == 1 || (fusion->x_bias == nullptr && fusion->gate_bias == nullptr &&
                                                 fusion->x_scale == nullptr && fusion->gate_scale == nullptr));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        if (fusion->row_groups) {
            GGML_ASSERT(!ids && fusion->row_groups->type == GGML_TYPE_I32 && fusion->row_group_rows > 0);
            fusion_local.row_groups     = (const int32_t *) fusion->row_groups->data;
            fusion_local.row_group_rows = (uint32_t) fusion->row_group_rows;
            fusion_local.row_groups_cap = (uint32_t) (fusion->row_groups->ne[0] - 1);
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    // GGML_HIP_MMVQ_PAD_3_6=1: run the 3- and 6-column MVQ through the 4- and 8-column instantiations. On gfx12 those
    // two instantiations are ~2.3x slower per byte than their neighbours (q8-matmul-bench, 12288x2048 Q8_0: 175 us
    // for 3 columns against 76 us for 4 and 70 us for 1), which is the 1-stream verify width. The extra columns hold
    // a copy of column 0 and their outputs are dropped; each column is an independent dot product, so the real
    // columns come out bit-identical. Plain F32 MUL_MAT only (no ids, no fusion, one channel and sample).
    static const bool pad_3_6 = getenv("GGML_HIP_MMVQ_PAD_3_6") != nullptr && atoi(getenv("GGML_HIP_MMVQ_PAD_3_6")) != 0;
    if (pad_3_6 && !ids && fusion == nullptr && src0->type == GGML_TYPE_Q8_0 && dst->type == GGML_TYPE_F32 &&
            (ncols_dst == 3 || ncols_dst == 6) && nchannels_dst == 1 && ne3 == 1 && dst->nb[1] == ne0 * ts_dst &&
            src1->nb[1] == ne10 * ts_src1) {
        const int64_t pad          = ncols_dst == 3 ? 4 : 8;
        const size_t  col_y_bytes  = (size_t) stride_col_y * sizeof(block_q8_1);
        const size_t  col_d_bytes  = (size_t) ne0 * ts_dst;
        ggml_cuda_pool_alloc<char> y_pad(ctx.pool());
        ggml_cuda_pool_alloc<char> d_pad(ctx.pool());
        y_pad.alloc((size_t) pad * col_y_bytes);
        d_pad.alloc((size_t) pad * col_d_bytes);
        CUDA_CHECK(cudaMemcpyAsync(y_pad.get(), src1_q8_1_d, (size_t) ncols_dst * col_y_bytes, cudaMemcpyDeviceToDevice, stream));
        for (int64_t j = ncols_dst; j < pad; j++) {
            CUDA_CHECK(cudaMemcpyAsync(y_pad.get() + j * col_y_bytes, src1_q8_1_d, col_y_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        mul_mat_vec_q_switch_type(
            src0->data, src0->type, y_pad.get(), nullptr, fusion_local, d_pad.get(), GGML_TYPE_F32, ne00,
            ne01, pad, ne0, s01, stride_col_y, ne0,
            ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
            ne03, ne3, s03, s13, s3, 0, stream, &ctx.pool());
        for (int64_t j = 0; j < ncols_dst; j++) {
            CUDA_CHECK(cudaMemcpyAsync((char *) dst_d + j * stride_col_dst * ts_dst, d_pad.get() + j * col_d_bytes,
                col_d_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream, &ctx.pool());
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream, &ctx.pool(id));

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

// a 2D matmul over src1 rows the caller already wrote as q8_1 (stride_col_y blocks per row), f32 dst
void ggml_cuda_mul_mat_vec_q_preq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const void * y_q8_1,
        int64_t ncols_dst, int64_t stride_col_y, float * dst, int64_t stride_col_dst) {
    GGML_ASSERT(ncols_dst >= 1 && ncols_dst <= MMVQ_MAX_BATCH_SIZE && src0->ne[2] == 1 && src0->ne[3] == 1);
    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    ggml_cuda_mm_fusion_args_device fusion_local{};
#if defined(GGML_USE_HIP)
    fusion_local.la = ctx.la_pub;
#endif
    mul_mat_vec_q_switch_type(
        src0->data, src0->type, y_q8_1, nullptr, fusion_local, dst, GGML_TYPE_F32, src0->ne[0],
        src0->ne[1], ncols_dst, src0->ne[1], s01, stride_col_y, stride_col_dst,
        1, 1, 1, 0, 0, 0,
        1, 1, 0, 0, 0, 0, ctx.stream(), &ctx.pool());
}

// q8_0 x pre-quantized q8_1 rows split along K: partial sums of slice z go to
// partial[z][ncols_dst][nrows] (f32), the caller sums the nsplit slabs
template <int c_ncols_dst>
static int mmvq_q8_0_splitk_launch(const ggml_tensor * src0, const void * y_q8_1, int64_t stride_col_y,
        float * partial, int nsplit, cudaStream_t stream, const ggml_cuda_mm_fusion_args_device & fusion) {
    constexpr ggml_type type = GGML_TYPE_Q8_0;
    const int nrows_x = (int) src0->ne[1];
    const int ncols_x = (int) src0->ne[0];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const mmvq_parameter_table_id table_id = get_device_table_id(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, 1, 1, warp_size, table_id, false, false, true);
    const int blocks_per_row  = ncols_x / QK8_0;
    const int blocks_per_iter = get_vdr_mmvq(type) * (int) (dims.second.x*dims.second.y) / ggml_cuda_type_traits<type>::qi;
    const int split_len = (((blocks_per_row + nsplit - 1) / nsplit + blocks_per_iter - 1) / blocks_per_iter) * blocks_per_iter;
    nsplit = (blocks_per_row + split_len - 1) / split_len;
    const dim3 grid(dims.first.x, 1, (unsigned) nsplit);
    const uint3 one = init_fastdiv_values(1);
    const int64_t s01 = src0->nb[1] / ggml_type_size(type);
    mul_mat_vec_q<type, c_ncols_dst, false, false, false, true><<<grid, dims.second, 0, stream>>>(
        src0->data, y_q8_1, nullptr, fusion, partial, GGML_TYPE_F32, (uint32_t) ncols_x, (uint32_t) nrows_x, one,
        (uint32_t) s01, (uint32_t) stride_col_y,
        /*stride_col_dst*/ (uint32_t) nrows_x, one, 0, 0,
        /*stride_channel_dst*/ (uint32_t) (c_ncols_dst*nrows_x), one, 0, 0,
        /*stride_sample_dst*/ (uint32_t) (c_ncols_dst*nrows_x), 0, (uint32_t) split_len);
    return nsplit;
}

int ggml_cuda_mul_mat_vec_q8_0_preq_splitk(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const void * y_q8_1,
        int64_t ncols_dst, int64_t stride_col_y, float * partial, int nsplit) {
    GGML_ASSERT(src0->type == GGML_TYPE_Q8_0 && src0->ne[2] == 1 && src0->ne[3] == 1);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_mm_fusion_args_device fusion{};
#if defined(GGML_USE_HIP)
    fusion.la = ctx.la_pub;
#endif
    switch (ncols_dst) {
        case 1: nsplit = mmvq_q8_0_splitk_launch<1>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        case 2: nsplit = mmvq_q8_0_splitk_launch<2>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        case 3: nsplit = mmvq_q8_0_splitk_launch<3>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        case 4: nsplit = mmvq_q8_0_splitk_launch<4>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        case 5: nsplit = mmvq_q8_0_splitk_launch<5>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        case 6: nsplit = mmvq_q8_0_splitk_launch<6>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        case 7: nsplit = mmvq_q8_0_splitk_launch<7>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        case 8: nsplit = mmvq_q8_0_splitk_launch<8>(src0, y_q8_1, stride_col_y, partial, nsplit, stream, fusion); break;
        default: GGML_ABORT("ncols_dst %d", (int) ncols_dst);
    }
    CUDA_CHECK(cudaGetLastError());
    return nsplit;
}

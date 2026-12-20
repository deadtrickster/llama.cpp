#include "common-context.cuh"
#include "mm.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
#define MMVQ_MAX_GROUP_SIZE 8 // Max. MUL_MATs per MMVQ group, it sizes the kernel argument arrays that each block searches for its matrix.
#define MMVQ_MAX_GROUP_BATCH_SIZE 4 // Max. src1 columns of an MMVQ group (decode and spec-decode verify), wider batches run each MUL_MAT alone.

#define MOE_GROUPED_MAX_COLS 16 // [moe-grouped] widest MUL_MAT_ID the grouped kernel takes

// [moe-grouped] token rows up to which GGML_CUDA_MOE_GROUPED runs a MUL_MAT_ID through MMVQ's grouped kernel, 0 = off
int ggml_cuda_moe_grouped_nv_max_cols();

// [moe-grouped] GGML_CUDA_MOE_GROUPED_FUSE=1: the grouped kernel also takes a fused gate/up + GLU past the per-pair limit
bool ggml_cuda_moe_grouped_fuse_ok(const ggml_tensor * up);

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

// Logs once, when GGML_HIP_MMQ_MOE_ROWS is set, the first MVQ MUL_MAT_ID the tuned RDNA3 table
// would have handed to MMQ: the dispatch proof for a decode-shape measurement.
void ggml_cuda_mmvq_mmid_log_once(ggml_type type, int64_t nrows, int64_t n_experts, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// n MUL_MATs on the same 2D F32 src1, each in the MMVQ path: src1 is quantized at most once and the MUL_MATs of each weight type run in one launch.
void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

// whether ggml_cuda_mul_mat_vec_q_group has a kernel for this weight type
bool ggml_cuda_mul_mat_vec_q_group_supports_type(ggml_type type);

// whether this MUL_MAT alone would take the MMVQ split-K path; such a MUL_MAT stays out of groups
bool ggml_cuda_mul_mat_vec_q_group_keeps_split_k(const ggml_tensor * node, int device);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// a 2D matmul over src1 rows the caller already wrote as q8_1 (stride_col_y blocks per row), f32 dst
void ggml_cuda_mul_mat_vec_q_preq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const void * y_q8_1,
        int64_t ncols_dst, int64_t stride_col_y, float * dst, int64_t stride_col_dst);

// q8_0 x pre-quantized q8_1 rows split along K into at most nsplit slices: partial[z][ncols_dst][nrows] (f32),
// summed by the caller; returns the slices launched
int ggml_cuda_mul_mat_vec_q8_0_preq_splitk(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const void * y_q8_1,
        int64_t ncols_dst, int64_t stride_col_y, float * partial, int nsplit);

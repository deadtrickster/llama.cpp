#pragma once

#include "common.cuh"

// Grouped persistent decode path for NVFP4 MUL_MAT_ID, behind GGML_CUDA_MOE_GROUPED.
struct ggml_cuda_moe_grouped_args {
    ggml_cuda_mm_fusion_args_device fusion;
    const void * src0;
    const int32_t * ids;
    const block_q8_1 * xq;
    float * dst;
    uint32_t n_experts;
    uint32_t n_rows;
    uint32_t n_blocks;
    uint32_t s01;
    uint32_t s02;
    uint32_t n_tokens;
    uint32_t n_used;
    uint32_t n11;
    uint32_t ids_stride;
    uint32_t y_row_blocks;
    uint32_t stride_col_dst;
    uint32_t stride_channel_dst;
    int copy_width;
};

bool ggml_cuda_moe_grouped_enabled();

// true when the flag is on and the op fits the grouped NVFP4 decode path.
bool ggml_cuda_moe_grouped_eligible(const ggml_tensor * src0, const ggml_tensor * src1,
                                    const ggml_tensor * ids, const ggml_tensor * dst,
                                    const ggml_cuda_mm_fusion_args_host * fusion);

bool ggml_cuda_moe_grouped_launch(const ggml_cuda_moe_grouped_args & args, cudaStream_t stream);

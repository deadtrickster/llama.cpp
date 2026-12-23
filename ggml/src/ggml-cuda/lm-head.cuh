#pragma once

#include "common.cuh"

// [lm-head-2stage] internal ops of the two-stage LM head, see ggml_compute_forward_lm_head_* in ggml-cpu/ops.cpp
bool ggml_cuda_lm_head_blocks_supported(const ggml_tensor * op);
void ggml_cuda_op_lm_head_blocks(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_lm_head_rows_supported(const ggml_tensor * op);
void ggml_cuda_op_lm_head_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_lm_head_check_supported(const ggml_tensor * op);
void ggml_cuda_op_lm_head_check(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_lm_head_guard_supported(const ggml_tensor * op);
void ggml_cuda_op_lm_head_guard(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_lm_head_fallback_supported(const ggml_tensor * op);
void ggml_cuda_op_lm_head_fallback(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

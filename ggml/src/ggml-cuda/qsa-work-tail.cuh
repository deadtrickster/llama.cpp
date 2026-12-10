#pragma once

#include "common.cuh"

void ggml_cuda_op_qsa_work_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

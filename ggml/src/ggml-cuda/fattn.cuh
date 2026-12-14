#include "common-context.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// GGML_CUDA_QSA_SPARSE_IDS, read per call so a test can run both arms in one process
bool ggml_cuda_qsa_sparse_ids_flag();
bool ggml_cuda_qsa_sparse_ids_debug_flag();

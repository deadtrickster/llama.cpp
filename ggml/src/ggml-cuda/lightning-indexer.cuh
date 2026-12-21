#include "common-context.cuh"

// k_rows/k_ids: the source and the I32 row ids of a GET_ROWS that would produce src[1], read in place
void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * k_rows = nullptr,
        const int32_t * k_ids = nullptr);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
// the 4-head WMMA route (GGML_HIP_INDEXER_WMMA) for dst without a fused gather, see GGML_HIP_QSA_SEL_FUSED
bool ggml_cuda_lightning_indexer_wmma_route(const ggml_tensor * dst);

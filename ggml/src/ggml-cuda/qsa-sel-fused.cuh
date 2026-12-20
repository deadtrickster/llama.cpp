#include "common-context.cuh"

// GGML_HIP_QSA_SEL_FUSED: li = LIGHTNING_INDEXER, tk = TOP_K of its score. Writes tk and the score at the picks only,
// the same set the unfused WMMA indexer and top-k give. False (nothing launched) when the shapes or routes differ
bool ggml_cuda_qsa_sel_fused(ggml_backend_cuda_context & ctx, ggml_tensor * li, ggml_tensor * tk);

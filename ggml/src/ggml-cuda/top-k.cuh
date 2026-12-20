#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// whether dst picks every value above the k-th largest, then its ties from the lowest column (the radix and LDS
// kernels): the set is then a function of the values alone
bool ggml_cuda_top_k_lowest_column_ties(const ggml_tensor * dst);

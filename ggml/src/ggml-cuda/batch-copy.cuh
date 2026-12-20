#pragma once

#include "ggml-backend.h"

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

// pin a host range for DMA and direct device access, remembered so copies into it skip their own registration
bool ggml_cuda_pin_host(void * host, size_t size);
void ggml_cuda_unpin_host(void * host);

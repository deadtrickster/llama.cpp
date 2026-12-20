#pragma once

#include "ggml.h"

// GGML_HIP_QSA_PAD_SKIP: points a view of a no-op PAD at the PAD's source, so the attention reads the source and the
// PAD copy is skipped. Host-only, so a CPU test can call it.
static inline void ggml_cuda_qsa_pad_skip_repoint(ggml_tensor * view, const ggml_tensor * pad) {
    view->data = (char *) pad->src[0]->data + ((char *) view->data - (char *) pad->data);
}

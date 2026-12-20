#pragma once

#include "ggml.h"

// GGML_HIP_QSA_PAD_SKIP: points a view of a no-op PAD at the PAD's source, so the attention reads the source and the
// PAD copy is skipped. A reused graph is computed again without a new allocation: the pointer comes from view_offs,
// never from the view's current data, so every evaluation gives the same one. Host-only, so a CPU test can call it.
static inline void ggml_cuda_qsa_pad_skip_repoint(ggml_tensor * view, const ggml_tensor * pad) {
    GGML_ASSERT(view->view_src == pad);
    view->data = (char *) pad->src[0]->data + view->view_offs;
}

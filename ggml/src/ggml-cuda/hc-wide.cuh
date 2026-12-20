#pragma once

#include "common-context.cuh"

// GGML_HIP_HC_DEC_WIDE: the HC_DEC fused read for graphs of 9 .. GGML_HIP_HC_DEC_WIDE_MAX (default 32, at most 128)
// rows. Returns the widest graph HC_DEC takes: 8 without the flag.
int ggml_cuda_hc_dec_max_rows();

// hc_up rows q8_0 [n_lo] x the q8_1 lo rows, with the gated stream mean as epilogue, for nt rows in tiles of 32:
// mixed = pre_scale * sum_s xn * sigmoid(gate). Per row the same arithmetic as the 8-row fused up kernel.
void ggml_cuda_hc_dec_wide_up(cudaStream_t stream, const char * w_up, int64_t nb_up, const void * ql, int64_t sql, int n_lo,
        const float * xn, int n_embd, float * mixed, int64_t sd1, float pre_scale, int nt);

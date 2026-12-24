#pragma once

#include "common-context.cuh"
#include "unary.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
// T: the type of x and the result, the window is read rounded to T
template <typename T>
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const T *       x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);

// [gdn-inproj-conv] GGML_HIP_GDN_INPROJ_CONV: a state-form conv (K 4) whose silu output a GEMM epilogue writes. The
// epilogue convolves every row whose window lies in its 64-token span; the first 3 rows of each span and the cells
// are left to ggml_cuda_conv_edges_run, which reads the raw GEMM rows the epilogue kept.
#define GGML_CUDA_CONV_EDGE_SPAN 64

struct ggml_cuda_conv_edges {
    const float *   w;         // taps {4, C}, channel c at c*ws
    int64_t         ws;
    const float *   past;      // hist ? (c*past_s0 + col*past_s1) : (col*past_s0 + c*past_s1)
    int64_t         past_s0;
    int64_t         past_s1;
    const int32_t * idx;       // the window columns of a channel-major history, null: time-major past
    float *         cell;      // laid out like past
    int64_t         cell_s0;
    int64_t         cell_s1;
    int64_t         C;
    int64_t         n_t;
    int64_t         n_d;
};

// the arithmetic of ssm_conv_state_f32: the taps in order from a zero sum, then silu
static __device__ __forceinline__ float ggml_cuda_conv4_silu(float x0, float x1, float x2, float x3,
        float w0, float w1, float w2, float w3) {
    float sumf = 0.0f;
    sumf += x0*w0;
    sumf += x1*w1;
    sumf += x2*w2;
    sumf += x3*w3;
    return ggml_cuda_op_silu_single(sumf);
}

// fills e from a state-form SSM_CONV of one sequence with 4 taps and at most 3 cells; null when the conv is another
// form, else the reason it is not
const char * ggml_cuda_conv_edges_from(const ggml_tensor * conv, ggml_cuda_conv_edges & e);

// the first 3 rows of every span of out and the cells, from the raw rows (stride ldr) the epilogue kept: the
// first and last 3 of each span and the last 3 overall
void ggml_cuda_conv_edges_run(const ggml_cuda_conv_edges & e, const float * raw, int64_t ldr, float * out, cudaStream_t stream);

// the unfused conv + silu over x (stride ldx) into out and cell, for the GGML_HIP_GDN_INPROJ_CONV=2 comparison
void ggml_cuda_conv_edges_ref(const ggml_cuda_conv_edges & e, const float * x, int64_t ldx, float * out, float * cell, cudaStream_t stream);

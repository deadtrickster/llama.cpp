#pragma once

#include "common-context.cuh"

// [gdn-dec8] the GDN of a verify step (1-8 tokens) as one kernel: the prologue, the replay of the pending tokens,
// the recurrence, the stores of the state and of the new pending inputs, and the gated rms norm of the output
// (rms_norm * w * sigmoid(z)). See ggml_cuda_try_fuse_gdn_dec8.

static constexpr int GGML_CUDA_GDN_DEC8_MAX_TOKENS = 8;

struct ggml_cuda_gdn_dec8_args {
    // the raw inputs of the prologue (see ggml_cuda_gated_delta_net_prologue); v and q, k share their strides
    const float * q;
    const float * k;
    const float * v;
    const float * alpha;
    const float * beta;
    const float * dt;
    const float * a;
    int64_t sq1, sq2, sq3; // head, token, seq strides in floats
    int64_t sv1, sv2, sv3;
    int64_t sb1, sb2, sb3; // of beta, alpha has the same
    float   eps;           // of the q, k rms_norm
    float   qk_scale;      // of the scale after it
    float   scale;         // of the attention output, 1/sqrt(S)

    const float * state_in;  // [S, S, H, n_seqs]
    float *       state_out; // the cache rows of the cells, may be state_in

    int H;
    int H_k;
    int n_tokens;

    // the pending tokens of the cells: k [S, H_k], v [S, H], g and beta [H] per token
    const float *   pk;
    const float *   pv;
    const float *   pg;
    const float *   pb;
    const int32_t * n_rep; // [n_seqs]
    int64_t pk1, pk2, pk3; // head, token, seq strides in floats
    int64_t pv1, pv2, pv3;
    int64_t pg1, pg2, pg3; // of pb too
    bool    keep;          // the state after the replay is stored, not the final one

    // the pending rows the inputs of the new tokens are stored into: k, v, g, beta
    float * st[4];
    int64_t st2[4]; // token stride in floats
    int64_t st3[4]; // seq stride in floats

    // epilogue: out = rms_norm(attn, eps_norm) * w * sigmoid(z), attn and out [S, H, n_tokens, n_seqs] contiguous
    float *       attn;
    float *       out;
    const float * z;
    int64_t       sz1, sz2, sz3;
    const float * w; // [S]
    float         eps_norm;
};

// GGML_HIP_GDN_DEC8=1 (HIP only, default off): see ggml_cuda_try_fuse_gdn_dec8
bool ggml_cuda_gdn_dec8_enabled();

// in_place: pk, pv, pg, pb are the rows st[] writes; the stores of a row then wait for its readers
// returns false, and launches nothing, when the device or the stream cannot run it
bool ggml_cuda_gdn_dec8_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_dec8_args & args, int n_seqs, bool in_place);

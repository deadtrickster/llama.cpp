#include "common-context.cuh"
#include "spec-accept.cuh"

#define CUDA_SPEC_ACCEPT_BLOCK_SIZE 256

// The greedy accept of one verify round: one block decides the accepted prefix from the sampled picks
// and the batch tokens, writes the round's state slot and copies the accepted token's h_nextn row to
// the scratch row the next draft round reads, so neither the picks nor the h row leave the card.
static __global__ void spec_accept_kernel(
        const int32_t * __restrict__ picks,
        const int32_t * __restrict__ tokens,
        const int8_t  * __restrict__ eog,
        const int32_t * __restrict__ pos,
        const char    * __restrict__ h_nextn,
        int32_t       * __restrict__ state,
        const int64_t W, const int64_t row0, const int64_t dst_row, const int64_t prev_row,
        const int64_t n_embd, const int64_t n_vocab, const size_t nb_h1) {
    __shared__ int64_t k_sh;

    if (threadIdx.x == 0) {
        int64_t k = W - 1;
        for (int64_t i = 0; i < W - 1; ++i) {
            const int32_t q = picks[i];
            // a pick that differs from the drafted token ends the round, and so does an EOG before the last draft row
            if (q < 0 || q >= n_vocab || q != tokens[row0 + i + 1] || (eog[q] != 0 && i + 1 < W - 1)) {
                k = i;
                break;
            }
        }
        k_sh = k;

        state[0] = (int32_t) k;          // accepted draft tokens
        state[1] = (int32_t) W;
        state[2] = (int32_t) (W - 1 - k); // rows the verify drops
        state[3] = picks[k];              // the round's last token
        state[4] = pos[row0 + k] + 1;     // its next position
        state[5] = (int32_t) (row0 + k);  // its h_nextn row
        state[6] = (int32_t) dst_row;     // where that row was copied
        state[7] = picks[k] >= 0 && picks[k] < n_vocab && eog[picks[k]] != 0 ? 1 : 0;
        for (int64_t i = 0; i <= k; ++i) {
            state[8 + i] = picks[i];
        }
    }
    __syncthreads();

    if (h_nextn == nullptr) {
        return;
    }

    const int64_t k   = k_sh;
    float * dst = (float *) (h_nextn + dst_row*nb_h1);
    // the catch-up decode after this round reads the row the round before left here
    const float * prev = (const float *) (h_nextn + prev_row*nb_h1);
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        ((float *) prev)[i] = dst[i];
    }
    __syncthreads();

    const float * src = (const float *) (h_nextn + (row0 + k)*nb_h1);
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void ggml_cuda_op_spec_accept(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * picks   = dst->src[0];
    const ggml_tensor * tokens  = dst->src[1];
    const ggml_tensor * eog     = dst->src[2];
    const ggml_tensor * pos     = dst->src[3];
    const ggml_tensor * h_nextn = dst->src[4];
    const ggml_tensor * state   = dst->src[5];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int64_t W         = p[0];
    const int64_t row0      = p[1];
    const int64_t dst_row  = p[2];
    const int64_t n_embd   = p[3];
    const int64_t state_off = p[4];
    const int64_t n_vocab  = p[5];
    const int64_t prev_row = p[6];

    GGML_ASSERT(picks->type == GGML_TYPE_I32 && picks->ne[0] == W && picks->nb[0] == sizeof(int32_t));
    GGML_ASSERT(tokens->type == GGML_TYPE_I32 && row0 + W <= tokens->ne[0]);
    GGML_ASSERT(eog->type == GGML_TYPE_I8 && eog->ne[0] == n_vocab);
    GGML_ASSERT(pos->type == GGML_TYPE_I32 && row0 + W <= pos->ne[0]);
    GGML_ASSERT(state->type == GGML_TYPE_I32);

    cudaStream_t stream = ctx.stream();

    const char * h     = h_nextn != nullptr ? (const char *) h_nextn->data : nullptr;
    const size_t nb_h1 = h_nextn != nullptr ? h_nextn->nb[1] : 0;

    spec_accept_kernel<<<1, CUDA_SPEC_ACCEPT_BLOCK_SIZE, 0, stream>>>(
            (const int32_t *) picks->data, (const int32_t *) tokens->data, (const int8_t *) eog->data,
            (const int32_t *) pos->data, h, (int32_t *) state->data + state_off,
            W, row0, dst_row, prev_row, n_embd, n_vocab, nb_h1);
}

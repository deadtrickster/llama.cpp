#pragma once

#include "ggml.h"

// [lm-head-2stage] Two-stage LM head. LLAMA_LM_HEAD_2STAGE=<ggml type> (e.g. q2_K, q3_K, q4_0) turns it on for the
// target and names the type of the screen, a requantized copy of the head every token is scored with. The row groups
// holding each output row's best screen scores are listed and only their rows of the real head are computed, the
// rest of the logits read -1e30. LLAMA_MTP_DRAFT_HEAD_2STAGE=<type> does the same for the MTP draft head.
// LLAMA_LM_HEAD_2STAGE_GROUP=<rows> (default 128) and LLAMA_LM_HEAD_2STAGE_BLOCKS=<groups per row> (default 64)
// size the shortlist. LLAMA_LM_HEAD_2STAGE_CHECK=1 computes the full head as well, outputs it, and counts on stderr
// how often the full head's argmax and top 20 fall outside the shortlist and how many listed logits differ.
// LLAMA_LM_HEAD_2STAGE_GUARD=1 makes the target head exact: a row whose top_k listed logits are not all above a bound
// on every unlisted logit (screen score plus the screen's error) gets the rest of the head computed, for all rows of
// the graph at once. Counts go to stderr.

bool llama_lm_head_2stage_enabled();

// the logits of head_w*cur through the two-stage head, or nullptr when it does not apply (off, too many rows, a
// shape the shortlist cannot split). draft: the MTP draft head's settings. tag names the check tensor.
// top_k: how many of a row's largest logits the guard must keep exact (1 for greedy)
ggml_tensor * llama_lm_head_2stage_build(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * head_w, ggml_tensor * cur,
        bool draft, bool allowed, int top_k = 20);

// after a compute: fold the check tensor of gf, if it has one, into the running counts
void llama_lm_head_2stage_collect(ggml_cgraph * gf);

// [draft-vocab] a draft head's logits over a token subset, scattered into full rows: sub F32 [n_sub, n], ids I32
// [n_sub] (each subset row's token id), neg F32 [n_vocab] of -1e30. Returns F32 [n_vocab, n]; tokens outside the
// subset read -1e30, so the sampler is unchanged
ggml_tensor * llama_draft_vocab_scatter(ggml_context * ctx, ggml_tensor * sub, ggml_tensor * ids, ggml_tensor * neg);

#pragma once

// [ingest] the chat endpoint's body-to-tokens step for a body received into an ingest ring

#include "server-common.h"
#include "server-ingest.h"

struct ingest_chat_ctx {
    const llama_vocab *        vocab = nullptr;
    mtmd_context *             mctx  = nullptr;
    const server_chat_params * chat_params = nullptr;
    bool                       chat_input_special = false;
    mtmd_helper_init_opt       init_opt = {};
};

// parses the request in slot like oaicompat_chat_params_parse() and returns what it returns. When the tokens are
// made here (have_tokens), they and the message spans replace tokenize_chat_prompt() and the session's spans
json ingest_chat_run(const ingest_chat_ctx & c, ingest_slot & slot, std::vector<raw_buffer> & files,
                     common_chat_session & session, server_tokens & tokens,
                     common_chat_msg_spans & spans, bool & have_tokens);

// microsecond marks of the last ingest_chat_run() on this thread, for benches
struct ingest_timing {
    int64_t start = 0, build = 0, render = 0, tokenize = 0, spans = 0, verify = 0, commit = 0;
    // heap calls at the same marks, when the counting shim is preloaded
    uint64_t a_start = 0, a_build = 0, a_render = 0, a_tokenize = 0, a_spans = 0, a_verify = 0, a_commit = 0;
};
ingest_timing & ingest_last_timing();

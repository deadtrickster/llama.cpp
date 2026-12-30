#include "server-ingest-chat.h"

#include "log.h"
#include "ggml.h"

#include <dlfcn.h>

// [alloc-count] heap calls of this step when the counting shim (tools/server/bench/alloc-count.c) is preloaded
static uint64_t alloc_calls() {
    using fn_t = void (*)(uint64_t *, uint64_t *);
    static const fn_t fn = (fn_t) dlsym(RTLD_DEFAULT, "llama_alloc_counts");
    uint64_t n = 0, b = 0;
    if (fn != nullptr) {
        fn(&n, &b);
    }
    return n;
}

// [ingest] roles of the request's messages: the matched prefix from the stubs, the tail from the parsed messages
static std::string ingest_role(const json & msg) {
    return msg.is_object() && msg.contains("role") && msg.at("role").is_string() ? msg.at("role").get<std::string>() : std::string();
}

ingest_timing & ingest_last_timing() {
    static thread_local ingest_timing t;
    return t;
}

json ingest_chat_run(const ingest_chat_ctx & c, ingest_slot & slot, std::vector<raw_buffer> & files,
                     common_chat_session & session, server_tokens & tokens,
                     common_chat_msg_spans & spans, bool & have_tokens) {
    ingest_request & ir   = slot.req;
    ingest_conv *    conv = ir.conv;
    const auto &     cfg  = ingest_get_config();
    const int64_t    t0   = ggml_time_us();
    const uint64_t   a0   = alloc_calls();
    ingest_timing &  tm   = ingest_last_timing();
    tm = ingest_timing();
    tm.start = t0;
    tm.a_start = a0;

    ingest_count(&ingest_stats::requests);
    have_tokens = false;

    // tokenize_chat_prompt() tokenizes the prompt per part, or as one string with --chat-input-special
    const bool whole = c.chat_input_special;

    json body_parsed;
    std::vector<json> msgs_new; // the messages this request adds, parsed, for the next turn's stubs
    bool hit = false;

    if (ir.tail_mode && conv != nullptr && ir.match_msgs <= conv->stubs.size()) {
        try {
            bool media = false;
            for (size_t i = 0; i < ir.match_msgs; i++) {
                media = media || conv->has_media[i];
            }
            if (!media) {
                json body = conv->pre_fields;
                json msgs = json::array();
                for (size_t i = 0; i < ir.match_msgs; i++) {
                    msgs.push_back(conv->stubs[i]);
                }
                for (const auto & m : ir.msgs) {
                    json pm = json::parse(std::string(ir.view(m.start, m.end)));
                    msgs.push_back(pm);
                    msgs_new.push_back(std::move(pm));
                }
                body["messages"] = std::move(msgs);
                for (const auto & f : ir.fields) {
                    const std::string key = json::parse(std::string(ir.view(f.key.start, f.key.end))).get<std::string>();
                    body[key] = json::parse(std::string(ir.view(f.val.start, f.val.end)));
                }
                tm.build = ggml_time_us();
                tm.a_build = alloc_calls();
                // the message spans are taken from the previous prompt or found below, not by rendering and
                // tokenizing every prefix again
                body_parsed = oaicompat_chat_params_parse(c.vocab, body, *c.chat_params, files, session,
                                                          /* allow_media_marker_parts */ false, /* message_spans */ false);
                tm.render = ggml_time_us();
                tm.a_render = alloc_calls();
                if (files.empty() && ingest_tokenize_tail(c.vocab, *conv, session.prompt(), whole, slot.tok)) {
                    hit = true;
                }
            }
        } catch (const std::exception & e) {
            // a request error is reported by the full path below, with the old path's words
            SRV_DBG("ingest: tail path gave up: %s\n", e.what());
        }
        if (!hit) {
            ingest_count(&ingest_stats::fallback);
            msgs_new.clear();
            files.clear();
            session = common_chat_session();
        }
    }

    // the full path: the old handler's steps on the received bytes
    std::vector<json> msgs_all;
    if (!hit) {
        json body = json::parse(std::string(ir.body()));
        if (conv != nullptr && body.is_object() && body.contains("messages") && body.at("messages").is_array()) {
            for (const auto & m : body.at("messages")) {
                msgs_all.push_back(m);
            }
        }
        // the turns' offsets are found by the render; their token counts come from the prompt's tokens below
        body_parsed = oaicompat_chat_params_parse(c.vocab, body, *c.chat_params, files, session,
                                                  /* allow_media_marker_parts */ false, /* message_spans */ 2);
        ingest_count(&ingest_stats::full);
    }

    // full-path tokens are made per part here too, so the next turn can reuse them; with media the old
    // tokenizer runs (in handle_completions_impl) and nothing is kept
    const bool keep = conv != nullptr && files.empty() && ir.scan_ok && !ir.doubt && ir.msgs_closed;
    // media in the conversation: later turns carry it in their history, so they skip the byte match
    if (conv != nullptr && !files.empty()) {
        conv->valid = false;
    }
    if (!hit && keep) {
        ingest_tokenize_full(c.vocab, session.prompt(), whole, slot.tok);
        if (cfg.verify) {
            const server_tokens vt = tokenize_chat_prompt(c.vocab, c.mctx, session, files,
                                                          c.chat_input_special, c.init_opt);
            // the text view: a server with a projector loaded keeps text-only prompts in mtmd-flagged tokens
            if (vt.has_media() || vt.get_text_tokens() != slot.tok.tokens) {
                SRV_WRN("ingest: conversation %s: per-part tokens differ from tokenize_chat_prompt\n", ir.key.c_str());
                ingest_count(&ingest_stats::verify_fail);
            } else {
                ingest_count(&ingest_stats::verify_ok);
            }
        }
    }

    if (hit || keep) {
        tokens = server_tokens(slot.tok.tokens, c.mctx != nullptr);
        have_tokens = true;
    }

    tm.tokenize = ggml_time_us();
    tm.a_tokenize = alloc_calls();
    // roles of every message of this request
    const auto role_at = [&](size_t i) -> std::string {
        if (hit) {
            return i < ir.match_msgs ? ingest_role(conv->stubs[i]) : ingest_role(msgs_new[i - ir.match_msgs]);
        }
        return i < msgs_all.size() ? ingest_role(msgs_all[i]) : std::string();
    };
    const size_t n_msgs = hit ? ir.match_msgs + msgs_new.size() : msgs_all.size();
    int32_t n_lead = 0;
    while ((size_t) n_lead < n_msgs && role_at(n_lead) == "system") {
        n_lead++;
    }
    int32_t first_user = -1;
    int32_t last_user  = -1;
    for (size_t i = 0; i < n_msgs; i++) {
        if (role_at(i) == "user") {
            if (first_user < 0) {
                first_user = (int32_t) i;
            }
            last_user = (int32_t) i;
        }
    }

    if (hit) {
        // message spans: a span inside the matched messages is the previous prompt's; one in the tail is found
        // the way the session does (the template's render of the messages before it), counted in the real tokens
        const bool bos = llama_vocab_get_add_bos(c.vocab);
        const auto turn_at = [&](size_t k) -> int32_t {
            const size_t chars = session.message_start_chars(k);
            const auto & pieces = slot.tok.pieces;
            // the segment holding the boundary: its first token, plus the tokens of its text up to the boundary
            size_t at = 0, seg = 0, seg_at = 0;
            for (size_t p = 0; p < pieces.size() && p < slot.tok.parts.size(); p++) {
                if (slot.tok.parts[p].seg) {
                    seg = p;
                    seg_at = at;
                }
                if (chars < at + pieces[p].len) {
                    break;
                }
                at += pieces[p].len;
            }
            if (pieces.empty()) {
                return 0;
            }
            int32_t pos = (int32_t) slot.tok.parts[seg].tok_off - (bos ? 1 : 0);
            std::string head;
            for (size_t p = seg; p < pieces.size() && seg_at + head.size() < chars; p++) {
                head.append(pieces[p].ptr, std::min(pieces[p].len, chars - seg_at - head.size()));
            }
            if (!head.empty() && !ingest_has_sentinel(head)) {
                pos += (int32_t) common_tokenize(c.vocab, head, false, whole || pieces[seg].mark == 0).size();
            }
            return pos;
        };
        spans = common_chat_msg_spans();
        if (n_lead > 0) {
            if (conv->preamble_msgs == n_lead && (size_t) n_lead <= ir.match_msgs) {
                spans.preamble_end = conv->preamble_end;
                spans.lead_ends    = conv->lead_ends;
            } else {
                for (int32_t k = 0; k < n_lead && spans.lead_ends.size() < 2; k++) {
                    spans.lead_ends.push_back(turn_at(k + 1));
                }
                spans.preamble_end = turn_at(n_lead);
            }
        }
        if (first_user >= 0) {
            const int32_t pos = first_user == conv->first_user_idx && (size_t) first_user < ir.match_msgs
                ? conv->first_user_pos : turn_at(first_user);
            spans.add(COMMON_CHAT_ROLE_USER, pos, 0);
            const int32_t lpos = last_user == conv->last_user_idx && (size_t) last_user < ir.match_msgs
                ? conv->last_user_pos : (last_user == first_user ? pos : turn_at(last_user));
            spans.add(COMMON_CHAT_ROLE_USER, lpos, 0);
        }
        ingest_count(&ingest_stats::hits);
        ingest_count(&ingest_stats::bytes_matched, ir.snap);
    } else if (have_tokens) {
        if (session.message_spans_pending()) {
            // whole-prompt tokens are cut at special tokens: a span is the segments before it and the rest of its
            // segment, not a tokenization of the prompt up to it. Per-part tokens count the old way
            std::string full;
            size_t tokenized = 0, direct = 0;
            const auto old_count = [&](size_t chars) {
                if (full.empty()) {
                    full = session.prompt().str();
                }
                return (int32_t) common_tokenize(c.vocab, full.substr(0, chars), false, true).size();
            };
            session.finish_message_spans([&](size_t chars) -> int32_t {
                int32_t n = whole ? ingest_prefix_tokens(c.vocab, slot.tok, chars, &tokenized) : -1;
                if (n < 0) {
                    direct++;
                    tokenized += chars;
                    n = old_count(chars);
                } else if (cfg.verify) {
                    const int32_t v = old_count(chars);
                    if (v != n) {
                        SRV_WRN("ingest: conversation %s: span at byte %zu counts %d tokens, the prefix tokenizes to %d\n",
                                ir.key.c_str(), chars, n, v);
                        ingest_count(&ingest_stats::verify_fail);
                        n = v;
                    }
                }
                return n;
            });
            ingest_count(&ingest_stats::span_tokenized, tokenized);
            ingest_count(&ingest_stats::span_direct, direct);
        }
        spans = session.message_spans();
    }
    ingest_count(&ingest_stats::bytes_scanned, ir.size - ir.snap);

    tm.spans = ggml_time_us();
    tm.a_spans = alloc_calls();
    // the first hit of a conversation, or every hit with LLAMA_SERVER_INGEST_VERIFY, is checked against the
    // old path; a difference turns the byte match off for this conversation
    if (hit && (cfg.verify || !conv->verified)) {
        json vbody = json::parse(std::string(ir.body()));
        std::vector<raw_buffer> vfiles;
        common_chat_session vsession;
        json vparsed = oaicompat_chat_params_parse(c.vocab, vbody, *c.chat_params, vfiles, vsession);
        server_tokens vt = tokenize_chat_prompt(c.vocab, c.mctx, vsession, vfiles,
                                                c.chat_input_special, c.init_opt);
        const llama_tokens   a = vt.get_text_tokens();
        const llama_tokens & b = slot.tok.tokens;
        if (vt.has_media() || a != b) {
            size_t d = 0;
            while (d < a.size() && d < b.size() && a[d] == b[d]) {
                d++;
            }
            SRV_WRN("ingest: conversation %s: tail tokens differ from the full path at %zu (%zu vs %zu tokens), "
                    "byte match off for it\n", ir.key.c_str(), d, b.size(), a.size());
            ingest_count(&ingest_stats::verify_fail);
            conv->disabled = true;
            session     = std::move(vsession);
            body_parsed = std::move(vparsed);
            files       = std::move(vfiles);
            tokens      = std::move(vt);
            spans       = session.message_spans();
            ir.release();
            return body_parsed;
        }
        const common_chat_msg_spans & vs = vsession.message_spans();
        if (vs.preamble_end != spans.preamble_end || vs.spans.size() != spans.spans.size() ||
            (!vs.spans.empty() && (vs.spans.front().pos != spans.spans.front().pos || vs.spans.back().pos != spans.spans.back().pos))) {
            SRV_DBG("ingest: conversation %s: message spans differ from the full path's (preamble %d vs %d)\n",
                    ir.key.c_str(), spans.preamble_end, vs.preamble_end);
        }
        ingest_count(&ingest_stats::verify_ok);
        conv->verified = true;
    }

    tm.verify = ggml_time_us();
    tm.a_verify = alloc_calls();
    // keep this turn for the next one
    if (keep || hit) {
        if (!hit && ir.snap == 0) {
            conv->pre_fields = json::object();
            for (int i = 0; i < ir.messages_field && i < (int) ir.fields.size(); i++) {
                const auto & f = ir.fields[i];
                const std::string key = json::parse(std::string(ir.view(f.key.start, f.key.end))).get<std::string>();
                conv->pre_fields[key] = json::parse(std::string(ir.view(f.val.start, f.val.end)));
            }
            conv->est_pre = ingest_json_est(conv->pre_fields);
        }
        const std::vector<json> & added = hit ? msgs_new : msgs_all;
        const size_t keep_msgs = hit ? ir.match_msgs : (ir.snap > 0 ? ir.match_msgs : 0);
        // after a fallback past a match, msgs_all holds every message and the prefix stubs stay
        const size_t skip = hit ? 0 : keep_msgs;
        if (added.size() - skip == ir.msgs.size()) {
            ingest_commit_bytes(ir);
            // [ingest-cap] the stub estimate follows the vector: dropped tails subtract, pushed stubs add
            const size_t stubs_old = conv->stubs.size();
            for (size_t i = keep_msgs; i < stubs_old; i++) {
                conv->est_stubs -= ingest_json_est(conv->stubs[i]);
            }
            conv->stubs.resize(keep_msgs);
            if (keep_msgs > stubs_old) {
                conv->est_stubs += (keep_msgs - stubs_old) * ingest_json_est(json());
            }
            conv->has_media.resize(keep_msgs);
            for (size_t i = skip; i < added.size(); i++) {
                bool media = false;
                conv->stubs.push_back(ingest_stub_message(added[i], conv->stubs.size(), media));
                conv->est_stubs += ingest_json_est(conv->stubs.back());
                conv->has_media.push_back(media ? 1 : 0);
            }
            std::swap(conv->parts, slot.tok.parts);
            std::swap(conv->tmpl_text, slot.tok.tmpl_text);
            std::swap(conv->tokens, slot.tok.tokens);
            conv->preamble_msgs  = n_lead;
            conv->preamble_end   = spans.preamble_end;
            conv->lead_ends      = spans.lead_ends;
            conv->first_user_idx = first_user;
            conv->last_user_idx  = last_user;
            conv->first_user_pos = spans.spans.empty() ? -1 : (int32_t) spans.spans.front().pos;
            conv->last_user_pos  = spans.spans.empty() ? -1 : (int32_t) spans.spans.back().pos;
            conv->valid = true;
            // [ingest-cap] past the conversation's byte cap, keep nothing: the next turn takes the full path.
            // The table is n_convs caps by construction, so no conversation grows it without bound
            const size_t kept = ingest_conv_retained(*conv);
            if (kept > ingest_get_config().conv_cap_bytes) {
                ingest_conv_free_state(*conv);
            } else {
                conv->est = kept;
            }
        } else {
            conv->valid = false;
        }
    }

    const int64_t t1 = ggml_time_us();
    tm.commit = t1;
    tm.a_commit = alloc_calls();
    ingest_set_last(hit, (uint64_t) (t1 - t0), tm.a_commit - a0);
    SRV_INF("ingest: %s %s, %zu msgs, %zu bytes matched, %zu scanned, %zu tokens reused, %zu bytes tokenized, "
            "%.2f ms, %llu allocs\n",
            ir.key.empty() ? "-" : ir.key.c_str(), hit ? "hit" : "full", n_msgs, (size_t) ir.snap,
            (size_t) (ir.size - ir.snap), hit ? slot.tok.n_reused : (size_t) 0, slot.tok.n_tokenized, (t1 - t0) / 1000.0,
            (unsigned long long) (alloc_calls() - a0));

    // the conversation is free for its next request; the ring goes back when the handler returns
    ir.release();
    return body_parsed;
}


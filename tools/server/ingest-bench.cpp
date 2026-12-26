// [ingest] body-to-tokens, old path against the ingest path, on a sequence of turn bodies of one conversation.
// Loads only a model's vocab. Prints per turn: bytes, tokens, ms and heap calls of each path, and whether the
// tokens are identical. Heap calls need the counting shim: LD_PRELOAD=libllama-alloc-count.so.
//
// llama-ingest-bench -m vocab.gguf [--chat-template-file t.jinja] [--repeat N] [--no-chat-input-special] turn1.json ...

#include "server-ingest-chat.h"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static uint64_t heap_calls() {
    using fn_t = void (*)(uint64_t *, uint64_t *);
    static const fn_t fn = (fn_t) dlsym(RTLD_DEFAULT, "llama_alloc_counts");
    uint64_t n = 0, b = 0;
    if (fn != nullptr) {
        fn(&n, &b);
    }
    return n;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char ** argv) {
    std::string model_path, tmpl_path, key = "bench";
    int repeat = 1;
    bool skip_old = false;
    bool cis = true; // --chat-input-special, the server's default
    size_t piece = 64 << 10;
    std::vector<std::string> turns;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--chat-template-file" && i + 1 < argc) {
            tmpl_path = argv[++i];
        } else if (a == "--repeat" && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else if (a == "--piece" && i + 1 < argc) {
            piece = (size_t) atoll(argv[++i]);
        } else if (a == "--no-chat-input-special") {
            cis = false;
        } else if (a == "--skip-old") {
            skip_old = true;
        } else if (a == "--key" && i + 1 < argc) {
            key = argv[++i];
        } else {
            turns.push_back(a);
        }
    }
    if (model_path.empty() || turns.empty()) {
        fprintf(stderr, "usage: %s -m vocab.gguf [--chat-template-file t.jinja] [--repeat N] [--piece B] turn.json...\n", argv[0]);
        return 2;
    }
    common_log_set_verbosity_thold(-1);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (model == nullptr) {
        fprintf(stderr, "cannot load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    server_chat_params chat_params;
    chat_params.use_jinja         = true;
    chat_params.prefill_assistant = true;
    chat_params.reasoning_format  = COMMON_REASONING_FORMAT_DEEPSEEK;
    chat_params.tmpls             = common_chat_templates_init(model, tmpl_path.empty() ? "" : read_file(tmpl_path));
    chat_params.allow_image       = false;
    chat_params.allow_audio       = false;
    chat_params.allow_video       = false;

    std::vector<std::string> bodies;
    size_t biggest = 0;
    for (const auto & t : turns) {
        bodies.push_back(read_file(t));
        biggest = std::max(biggest, bodies.back().size());
    }

    common_params params;
    params.n_ctx      = (int32_t) std::max<size_t>(biggest / 8 + 1, 4096);
    params.n_parallel = 1;
    setenv("LLAMA_SERVER_INGEST", "1", 0);
    ingest_init(params);
    if (!ingest_get_config().enabled) {
        fprintf(stderr, "ingest did not start\n");
        return 1;
    }

    ingest_chat_ctx c;
    c.vocab       = vocab;
    c.chat_params = &chat_params;
    c.chat_input_special = cis;

    printf("%-4s %-3s %10s %9s %10s %10s %10s %10s %6s %s\n", "rep", "turn", "bytes", "tokens", "old_ms", "new_ms",
           "old_heap", "new_heap", "same", "path");
    int n_bad = 0;
    int n_span_diff = 0;
    for (int r = 0; r < repeat; r++) {
        const std::string conv_key = key + "-" + std::to_string(r);
        for (size_t t = 0; t < bodies.size(); t++) {
            const std::string & body = bodies[t];

            // the old path: the whole body parsed, rendered and tokenized
            const uint64_t a0 = heap_calls();
            const double   t0 = now_ms();
            llama_tokens old_tokens;
            std::string  old_err;
            common_chat_msg_spans old_spans, new_spans;
            try {
                if (skip_old) {
                    throw std::runtime_error("skipped");
                }
                json jb = json::parse(body);
                std::vector<raw_buffer> files;
                common_chat_session session;
                oaicompat_chat_params_parse(vocab, jb, chat_params, files, session);
                server_tokens st = tokenize_chat_prompt(vocab, nullptr, session, files, cis, {});
                old_tokens = st.get_tokens();
                old_spans = session.message_spans();
            } catch (const std::exception & e) {
                old_err = e.what();
            }
            const double   t1 = now_ms();
            const uint64_t a1 = heap_calls();

            // the ingest path: bytes into the ring in socket-sized pieces, matched, the tail parsed
            ingest_slot * slot = ingest_acquire_slot(nullptr);
            const uint64_t a2 = heap_calls();
            const double   t2 = now_ms();
            llama_tokens new_tokens;
            std::string  new_err;
            std::string  path = "full";
            {
                ingest_request & ir = slot->req;
                ir.key = conv_key;
                ingest_conv * conv = ingest_find_conv(ir.key, ir.conv_lock);
                ir.begin(&slot->ring, body.size(), conv);
                for (size_t off = 0; off < body.size(); off += piece) {
                    const size_t n = std::min(piece, body.size() - off);
                    slot->ring.write(body.data() + off, n);
                    ir.size += n;
                    ir.on_bytes();
                }
                ir.finish();
                try {
                    std::vector<raw_buffer> files;
                    common_chat_session session;
                    server_tokens tokens;
                    common_chat_msg_spans spans;
                    bool have = false;
                    const ingest_stats before = ingest_get_stats();
                    ingest_chat_run(c, *slot, files, session, tokens, spans, have);
                    if (!have) {
                        tokens = tokenize_chat_prompt(vocab, nullptr, session, files, cis, {});
                        spans = session.message_spans();
                    }
                    new_spans = spans;
                    new_tokens = tokens.get_tokens();
                    const ingest_stats after = ingest_get_stats();
                    path = after.hits > before.hits ? "hit" : (after.fallback > before.fallback ? "fallback" : "full");
                } catch (const std::exception & e) {
                    new_err = e.what();
                }
            }
            const double   t3 = now_ms();
            const uint64_t a3 = heap_calls();
            ingest_release_slot(slot);

            const bool same = skip_old ? true : old_err.empty() ? (new_err.empty() && old_tokens == new_tokens) : (old_err == new_err);
            if (!same) {
                n_bad++;
                size_t d = 0;
                while (d < old_tokens.size() && d < new_tokens.size() && old_tokens[d] == new_tokens[d]) {
                    d++;
                }
                fprintf(stderr, "DIFF rep %d turn %zu: first difference at token %zu (old %zu, new %zu) old_err=[%s] new_err=[%s]\n",
                        r, t, d, old_tokens.size(), new_tokens.size(), old_err.c_str(), new_err.c_str());
            }
            if (!skip_old && old_err.empty() && new_err.empty()) {
                const auto show = [](const common_chat_msg_spans & m) {
                    std::string out = "preamble " + std::to_string(m.preamble_end) + " lead";
                    for (int32_t e : m.lead_ends) {
                        out += " " + std::to_string(e);
                    }
                    out += " users";
                    for (const auto & sp : m.spans) {
                        out += " " + std::to_string(sp.pos);
                    }
                    return out;
                };
                if (show(old_spans) != show(new_spans)) {
                    n_span_diff++;
                    fprintf(stderr, "SPANS rep %d turn %zu: old [%s] new [%s]\n", r, t, show(old_spans).c_str(), show(new_spans).c_str());
                }
            }
            const ingest_timing & tm = ingest_last_timing();
            const auto ms = [](int64_t a, int64_t b) { return a > 0 && b > 0 ? (b - a) / 1000.0 : -1.0; };
            if (path == "hit") {
                fprintf(stderr, "  hit stages ms: build %.2f render %.2f tokenize %.2f spans %.2f verify %.2f commit %.2f\n",
                        ms(tm.start, tm.build), ms(tm.build, tm.render), ms(tm.render, tm.tokenize),
                        ms(tm.tokenize, tm.spans), ms(tm.spans, tm.verify), ms(tm.verify, tm.commit));
                fprintf(stderr, "  hit stages heap: build %llu render %llu tokenize %llu spans %llu verify %llu commit %llu\n",
                        (unsigned long long) (tm.a_build - tm.a_start), (unsigned long long) (tm.a_render - tm.a_build),
                        (unsigned long long) (tm.a_tokenize - tm.a_render), (unsigned long long) (tm.a_spans - tm.a_tokenize),
                        (unsigned long long) (tm.a_verify - tm.a_spans), (unsigned long long) (tm.a_commit - tm.a_verify));
            }
            printf("%-4d %-3zu %10zu %9zu %10.2f %10.2f %10llu %10llu %6s %s%s\n", r, t, body.size(), old_tokens.size(),
                   t1 - t0, t3 - t2, (unsigned long long) (a1 - a0), (unsigned long long) (a3 - a2), same ? "yes" : "NO",
                   path.c_str(), old_err.empty() ? "" : " (error)");
            fflush(stdout);
        }
    }
    const ingest_stats st = ingest_get_stats();
    printf("stats: requests %llu hits %llu full %llu fallback %llu verify_ok %llu verify_fail %llu\n",
           (unsigned long long) st.requests, (unsigned long long) st.hits, (unsigned long long) st.full,
           (unsigned long long) st.fallback, (unsigned long long) st.verify_ok, (unsigned long long) st.verify_fail);
    printf("message spans differing from the old path: %d\n", n_span_diff);
    printf("%s\n", n_bad == 0 ? "ALL IDENTICAL" : "DIFFERENCES FOUND");
    llama_model_free(model);
    return n_bad == 0 ? 0 : 1;
}

#include "server-connect.h"
#include "server-context.h"
#include "server-http.h"
#include "server-ingest.h"
#include "server-slot-sched.h"
#include "server-sched-observe.h"
#include "server-sched-eta.h"
#include "server-models.h"
#include "server-service.h"
#include "server-cors-proxy.h"
#include "server-storage.h"
#include "server-stream.h"
#include "server-tools.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <clocale>
#include <exception>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <mutex>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency
#include <unordered_map>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

#if !defined (_WIN32)
// shutdown_handler locks mutexes, so it cannot run inside a signal handler
// the signal handler wakes up server_signal_handlers, which calls shutdown_handler
// never freed, so a late signal cannot use a destroyed waiter
static server_fd_waiter * signal_waiter = nullptr;
static std::atomic<int> signal_received{0};
#endif

static void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        server_signal_exit("Received second interrupt, terminating immediately.\n");
    }
#if defined (_WIN32)
    // the console handler runs on its own thread, so it can call shutdown_handler directly
    shutdown_handler(signal);
#else
    server_signal_notify(*signal_waiter, signal_received, signal);
#endif
}

// how the server is run; everything is on when it is the llama-server binary
struct server_run_opts {
    bool install_signal_handlers = true; // off when embedded in llama-cli, which handles them itself
    bool resolve_model           = true; // download / resolve -hf and docker models; off when the caller did it already
};

// satisfies -Wmissing-declarations (used by llama command)
int llama_server(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();
void llama_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}


// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const server_queue_full & e) {
            // [queue-cap] the task queue is full: 503, not a server error
            error = ERROR_TYPE_UNAVAILABLE;
            message = e.what();
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

//
// shared by every role
//

static server_role_type server_role_detect(const common_params & params, server_role & role) {
    if (role.is_managed_by_router()) {
        return role.get_role();
    }
    // a server given no model is a router
    const bool has_model = !params.model.path.empty()
                        || !params.model.url.empty()
                        || !params.model.hf_repo.empty()
                        || !params.model.docker_repo.empty();
    return has_model ? SERVER_ROLE_INSTANCE : SERVER_ROLE_ROUTER;
}

// adjust the params for the role; returns false on a configuration error
static bool server_prepare_params(common_params & params, server_role_type role_type) {
    if (role_type != SERVER_ROLE_ROUTER && !params.service_sock.empty()) {
        SRV_ERR("%s", "--service-sock needs router mode, remove the model options (-m, -hf, ...) and spawn models through the service\n");
        return false;
    }

    if (role_type != SERVER_ROLE_ROUTER) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see https://github.com/ggml-org/llama.cpp/issues/12836
        if (params.embedding && params.n_batch > params.n_ubatch) {
            SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        // TODO @ngxson : fix this after the refactoring of the mtmd_encode interface, so the slots can run in parallel
        // TODO: handle the -hf case: model.path is empty until the model is downloaded, so enc-dec models
        //       from the hub are only caught after loading, in server_context_impl::load_model()
        if (!params.model.path.empty() && params.n_parallel != 1 && common_get_gguf_info(params.model.path).is_enc_dec) {
            SRV_WRN("%s", "encoder-decoder model, using n_parallel = 1\n");
            params.n_parallel = 1;
        }

        if (params.n_parallel < 0) {
            SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

            params.n_parallel = 4;
            params.kv_unified = true;
        }

        // --seq-max is a ceiling on sequence ids; every slot needs its own id below it
        if (params.n_seq_max > 0 && params.n_seq_max < params.n_parallel) {
            SRV_ERR("--seq-max (%d) must be >= --parallel (%d)\n", params.n_seq_max, params.n_parallel);
            return 1;
        }

        // [seats] --parallel is the floor; a cap below it is a contradiction
        if (params.n_parallel_max > 0 && params.n_parallel_max < params.n_parallel) {
            SRV_ERR("--parallel-max (%d) must be >= --parallel (%d)\n", params.n_parallel_max, params.n_parallel);
            return 1;
        }
    }

    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c
    // or with -c 0 for max context
    const bool ctx_pool_auto_sized = params.kv_unified_per_slot > 0 &&
                                     params.n_ctx == 0 &&
                                     (uint32_t) params.fit_params_min_ctx != UINT32_MAX;

    if (ctx_pool_auto_sized) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
        SRV_INF("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = %d * %d = %d\n", params.n_parallel,
                params.kv_unified_per_slot, params.n_ctx);
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // check early, so a missing llama-connect fails-fast
    if (params.server_connect) {
        const std::string reason = server_connect::unavailable_reason(params);
        if (!reason.empty()) {
            SRV_ERR("--connect is not available: %s\n", reason.c_str());
            return false;
        }
        params.server_connect_code = server_connect::resolve_code(params.server_connect_code);
    } else if (!params.server_connect_code.empty()) {
        // the code is only meaningful while the tunnel runs, and /props keys off it being set
        SRV_WRN("%s", "--connect-code is ignored without --connect\n");
        params.server_connect_code.clear();
    }

    return true;
}

// the API of every server; a router points the handlers in routes at its proxies before calling this
static void server_register_routes(server_http_context & ctx_http, server_routes & routes) {
    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models));
    ctx_http.post("/completion",               ex_wrapper(routes.post_completions)); // legacy
    ctx_http.post("/completions",              ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions",           ex_wrapper(routes.post_completions_oai));
    // [delta] a delta refusal is answered before a streaming request waits at the gate, so it keeps its 409
    const auto chat_precheck = ex_wrapper([&routes](const server_http_req & r) { return routes.precheck_chat(r); });
    ctx_http.post_ingest("/chat/completions",  ex_wrapper(routes.post_chat_completions), chat_precheck);
    // [ingest] counters of the byte-match path, for tests and benches
    ctx_http.get ("/ingest/stats",             ex_wrapper([](const server_http_req &) {
        const ingest_stats st = ingest_get_stats();
        auto res = std::make_unique<server_http_res>();
        json j {
            {"enabled",       ingest_get_config().enabled},
            {"requests",      st.requests},
            {"hits",          st.hits},
            {"full",          st.full},
            {"fallback",      st.fallback},
            {"verify_ok",     st.verify_ok},
            {"verify_fail",   st.verify_fail},
            {"bytes_matched", st.bytes_matched},
            {"bytes_scanned", st.bytes_scanned},
            {"span_tokenized", st.span_tokenized},
            {"span_direct",   st.span_direct},
            {"span_real_renders", common_chat_span_real_renders()},
            {"last_hit",      st.last_hit},
            {"last_us",       st.last_us},
            {"last_allocs",   st.last_allocs},
        };
        // [ingest-cap] what the conversation table keeps for the next turns, in bytes; off by default, the
        // same bytes as before without LLAMA_SERVER_INGEST_CONV_STATS
        if (ingest_conv_stats_on()) {
            j["conv_bytes"] = (uint64_t) ingest_conv_bytes();
            j["conv_cap"]   = (uint64_t) ingest_get_config().conv_cap_bytes;
        }
        res->data = safe_json_to_str(j);
        return res;
    }));
    // [sched] the last scheduling decisions (EXPLAIN) and the measured rates; 501 unless --sched-explain/--sched-stats
    ctx_http.get ("/sched/explain",            ex_wrapper([](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        const sched_observer * o = sched_observer_get();
        if (o == nullptr || !o->explain) {
            res->status = 501;
            res->data   = "{\"error\":\"start the server with --sched-explain N\"}";
            return res;
        }
        const auto num = [&](const char * key, long long def) {
            const std::string v = req.get_param(key);
            return v.empty() ? def : std::atoll(v.c_str());
        };
        sched_explain_ring::filter f;
        f.n    = (size_t) std::clamp<long long>(num("n", 100), 0, (long long) o->ring.capacity());
        f.task = (int32_t) num("task", -1);
        f.slot = (int32_t) num("slot", -1);
        f.since    = (uint64_t) std::max<long long>(0, num("since", 0));
        f.disagree = num("disagree", 0) != 0;
        const std::string type = req.get_param("type");
        for (int t = 0; t < SD_COUNT && !type.empty(); ++t) {
            if (type == sched_decision_name((uint8_t) t)) {
                f.type = t;
            }
        }
        if (!type.empty() && f.type < 0) {
            res->status = 400;
            res->data   = "{\"error\":\"unknown type\"}";
            return res;
        }
        res->data = o->explain_json(f);
        return res;
    }));
    // [eta] time to first token for a request of n prompt tokens whose deepest saved state is d tokens at src
    // (none, ram, disk/local, peer, vram), placed behind the line as the loop last published it. Always on.
    // An optional key (the conversation's X-Session-Id) found in memory here overrides d and src
    ctx_http.get ("/sched/eta",                ex_wrapper([](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        const auto num = [&](const char * key) -> size_t {
            const std::string v = req.get_param(key);
            return v.empty() ? 0 : (size_t) std::max(0LL, std::atoll(v.c_str()));
        };
        const size_t n   = num("n");
        const size_t d   = std::min(num("d"), n);
        std::string  sv  = req.get_param("src");
        eta_src      src = sv.empty() ? (d > 0 ? ETA_SRC_DISK : ETA_SRC_NONE) : eta_src_parse(sv.data(), sv.size());
        // key: X-Session-Id of the conversation; a box still holding it in memory prices it from there
        const std::string key = req.get_param("key");
        eta_meta     m;
        size_t       d_used   = 0;
        eta_src      src_used = src;
        const eta_parts p = eta_board_get().probe(n, src == ETA_SRC_NONE ? 0 : d, src, ggml_time_ms(), &m,
                                                  key.empty() ? 0 : eta_key_hash(key.data(), key.size()), &d_used,
                                                  &src_used);
        char buf[1024];
        const int len = eta_format_json(buf, sizeof(buf), p, m, n, d_used, src_used);
        res->data.assign(buf, (size_t) len);
        return res;
    }));
    ctx_http.get ("/sched/stats",              ex_wrapper([](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        const sched_observer * o = sched_observer_get();
        if (o == nullptr) {
            res->status = 501;
            res->data   = "{\"error\":\"start the server with --sched-stats or --sched-explain N\"}";
            return res;
        }
        res->data = o->stats_json(ggml_time_ms());
        return res;
    }));
    ctx_http.post_ingest("/v1/chat/completions", ex_wrapper(routes.post_chat_completions), chat_precheck);
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
    ctx_http.drain_exempt.insert(ctx_http.path_prefix + "/v1/chat/completions/control"); // [drain] the control of a request in flight
    ctx_http.post("/v1/responses",             ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/responses",                ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions",     ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/tts",                      ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech",          ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech",             ex_wrapper(routes.post_speech_oai));
    ctx_http.ws  ("/v1/realtime",              routes.ws_realtime);
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/systemone",             ex_wrapper(routes.post_systemone));
    ctx_http.post("/tokenize",                 ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",               ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",           ex_wrapper(routes.post_apply_template));
    // token counting
    ctx_http.post_ingest("/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post_ingest("/v1/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/messages/count_tokens",         ex_wrapper(routes.post_anthropic_count_tokens)); // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(routes.post_slots));
    // [probe] read-only warmth check, see docs/HARNESS-HINTS.md
    ctx_http.post("/v1/cache/probe",            ex_wrapper(routes.post_cache_probe));
    // [delta] the state a response id names, docs/delta-turns.md
    ctx_http.get ("/v1/delta/:response_id",     ex_wrapper(routes.get_delta_state));
    ctx_http.del ("/v1/sessions/:id",           ex_wrapper(routes.delete_session));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();
}

// resumable streaming, see server-stream.h: an instance binds the local session factories,
// a router binds proxies that resolve the owning child
static void server_register_stream_routes(
        server_http_context & ctx_http,
        const server_http_context::handler_t & stream_get,
        const server_http_context::handler_t & streams_lookup,
        const server_http_context::handler_t & stream_delete) {
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete));
}

// the features behind a flag, and the warning about the ones that must not face untrusted clients
// returns false when one of them fails to start
static bool server_setup_features(
        server_http_context & ctx_http,
        const common_params & params,
        server_mcp & mcp_mgr,
        server_tools & tools,
        server_ui_settings & ui_settings,
        server_role_type role_type) {
    // return 403 for disabled features
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)\n");
    }

    if (!params.chat_input_special) {
        // the legacy template engine does not mark user input
        if (!params.use_jinja) {
            SRV_ERR("%s", "--no-chat-input-special is not compatible with --no-jinja\n");
            return false;
        }
        SRV_WRN("%s", "--no-chat-input-special is experimental and not a security feature, do not rely on it to prevent prompt injection\n");
    }

    // tools can run shell commands: do not expose them to the network without auth
    const bool tools_enabled = !params.server_tools.empty() || !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty() || params.ui_mcp_proxy;
    const bool loopback_only = std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & h) {
        return string_ends_with(h, ".sock") || h == "localhost" || h == "::1" || h == "[::1]" || string_starts_with(h, "127.");
    });
    if (tools_enabled && !loopback_only && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        SRV_ERR("%s", "security: server tools, MCP servers or MCP proxy are enabled on a non-loopback address without an API key\n");
        SRV_ERR("%s", "set --api-key, bind to 127.0.0.1, or pass --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }

    std::vector<std::string> warn_names;
    if (role_type == SERVER_ROLE_ROUTER) {
        warn_names.push_back("router mode");
    }

    if (params.server_connect) {
        warn_names.push_back("peer-to-peer tunnel (llama-connect, experimental)");
    }

    // CORS proxy (EXPERIMENTAL, only used by Llama Chat for MCP)
    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_make_handler("GET",  params.ui_mcp_proxy_allow_private_urls)));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_make_handler("POST", params.ui_mcp_proxy_allow_private_urls)));
        warn_names.push_back(params.ui_mcp_proxy_allow_private_urls
            ? "MCP proxy (experimental, local and private addresses allowed)"
            : "MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return false;
    }

    // Llama Chat's settings in ~/.config/llama/ui.json
    ui_settings.setup(params, loopback_only || !params.api_keys.empty());
    ctx_http.get ("/storage/settings", ex_wrapper(ui_settings.handle_get));
    ctx_http.post("/storage/settings", ex_wrapper(ui_settings.handle_post));

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr, params.server_tools_runtime);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(tools.handle_tasks_events));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(tools.handle_tasks_output));
        ctx_http.post("/tools/tasks",        ex_wrapper(tools.handle_tasks_create));
        ctx_http.del ("/tools/tasks",        ex_wrapper(tools.handle_tasks_stop));
        if (!params.server_tools.empty()) {
            warn_names.push_back("server tools (experimental)");
        }
        if (!params.server_tools_runtime.empty()) {
            warn_names.push_back("tools runtime (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(res_403));
        ctx_http.post("/tools/tasks",        ex_wrapper(res_403));
        ctx_http.del ("/tools/tasks",        ex_wrapper(res_403));
    }

    if (!warn_names.empty()) {
        std::string features;
        for (const auto & name : warn_names) {
            if (!features.empty()) features += ", ";
            features += name;
        }
        SRV_WRN("security: %s enabled - do not expose to untrusted environments\n", features.c_str());
    }

    return true;
}

// must be declared after the variables used by shutdown_handler, so the thread is joined before they are destroyed
struct server_signal_handlers {
    std::thread th;
    std::atomic<bool> stopping{false};

    void install() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (signal_waiter == nullptr) {
            signal_waiter = new server_fd_waiter();
        }
        th = std::thread([this]() {
            std::vector<bool> ready;
            while (!stopping.load()) {
                signal_waiter->wait({}, ready, -1);
                const int signal = signal_received.exchange(0);
                if (signal != 0) {
                    shutdown_handler(signal);
                }
            }
        });
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset (&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    ~server_signal_handlers() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (th.joinable()) {
            stopping.store(true);
            signal_waiter->wake();
            th.join();
        }
#endif
    }
};

// once the HTTP server listens: log the addresses and spawn llama-connect if asked, so the port is
// bound and the child startup health check reaches us. the destructor of connect_proc stops it
static bool server_on_listening(server_http_context & ctx_http, const common_params & params, server_connect & connect_proc) {
    const auto & addresses = ctx_http.listening_addresses;
    for (auto it = addresses.begin(); it != addresses.end(); ++it) {
        if (std::find(addresses.begin(), it, *it) == it) {
            SRV_INF("listening on %s\n", it->c_str());
        }
    }

    if (params.server_connect && !connect_proc.start(params, ctx_http.port)) {
        SRV_ERR("%s", "exiting due to llama-connect error\n");
        return false;
    }
    return true;
}

// throttled download progress, shared by the download worker and the model instances
struct server_download_progress : public common_download_callback {
    // called under the lock, the files are downloaded in parallel threads
    std::function<void(const common_download_progress &)> on_progress;
    std::function<bool()> should_stop;
    // throttle each file on its own, a shared timer lets a small, fast file (e.g. a draft) starve the updates of the others
    std::mutex mutex;
    std::unordered_map<std::string, int64_t> last_progress_time;

    void notify(const common_download_progress & p) {
        std::lock_guard<std::mutex> lk(mutex);
        on_progress(p);
    }
    void on_start(const common_download_progress & p) override {
        notify(p);
    }
    void on_update(const common_download_progress & p) override {
        int64_t now = ggml_time_ms();
        // the first update of a file always passes, it carries the file's total size
        std::lock_guard<std::mutex> lk(mutex);
        auto it = last_progress_time.find(p.url);
        if (it != last_progress_time.end() && now - it->second < 100) {
            return;
        }
        last_progress_time[p.url] = now;
        on_progress(p);
    }
    void on_done(const common_download_progress & p, bool) override {
        notify(p);
    }
    bool is_cancelled() const override {
        return should_stop ? should_stop() : false;
    }
};

// download messages a child sends to the router, see server_models::handle_child_state()
static void server_notify_download_progress(server_role & role, const common_download_progress & p) {
    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"url", p.url},
        {"downloaded", p.downloaded},
        {"total", p.total},
    });
}

// ends the download phase; the router acts on the role of the child that sent it
static void server_notify_download_result(server_role & role, bool ok) {
    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"result", ok ? "download_finished" : "download_failed"},
    });
}

//
// download worker: a child of the router that pulls a model into the cache and reports the progress
//

static int server_run_download(common_params & params, server_role & role) {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);

    // monitor stdin for cancellation command from the router
    std::thread signal_thread = role.setup([cancelled](int) {
        cancelled->store(true, std::memory_order_relaxed);
    });

    server_download_progress dl;
    dl.on_progress = [&role](const common_download_progress & p) {
        server_notify_download_progress(role, p);
    };
    dl.should_stop = [cancelled]() {
        return cancelled->load(std::memory_order_relaxed);
    };

    bool ok = true;
    try {
        common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, params, &dl);
    } catch (const std::exception & e) {
        auto model_name = params.model.get_name();
        SRV_ERR("download failed for model name=%s: %s\n", model_name.c_str(), e.what());
        ok = false;
    }

    server_notify_download_result(role, ok);

    // router should send CMD_ROUTER_TO_CHILD_EXIT after receiving the result
    if (signal_thread.joinable()) {
        signal_thread.join();
    }

    SRV_INF("download completed %s\n", ok ? "successfully" : "with errors");
    return 0;
}

//
// measure worker: a child of the router, reports the memory a model needs without loading it
//

static int server_run_measure(common_params & params, server_role & role, common_models_handler & models_handler) {
    // the router sets --offline: only resolve the local path, never download
    try {
        common_models_handler_apply(models_handler, params);
    } catch (const std::exception & e) {
        SRV_ERR("failed to resolve model: %s\n", e.what());
        return 1;
    }

    const std::string model_name = params.model.get_name();

    // TODO: mmproj is not in llama_get_memory_breakdown, a multimodal model is underestimated
    json payload;
    try {
        common_memory_reports m = common_measure_memory(params);
        payload = {
            {"result",      "measured"},
            {"n_ctx_train", m.n_ctx_train},
            {"min",         server_model_memory(m.n_ctx_min, m.info_min).to_json()},
            {"max",         server_model_memory(m.n_ctx_max, m.info_max).to_json()},
        };
        SRV_INF("memory measured for model name=%s at n_ctx=%u (min) and n_ctx=%u (max)\n",
            model_name.c_str(), m.n_ctx_min, m.n_ctx_max);
    } catch (const std::exception & e) {
        SRV_ERR("failed to measure memory for model name=%s: %s\n", model_name.c_str(), e.what());
        payload = {
            {"result", "failed"},
            {"error",  e.what()},
        };
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_MEASURING), payload);
    return 0;
}

//
// router
//

// [shutdown-bound] a stop still waiting at its bound says what it waits on and exits: the supervisor's SIGKILL is
// minutes later and says nothing about what was abandoned
static void start_shutdown_watchdog() {
    const int64_t deadline = server_shutdown_deadline_us();
    if (deadline == 0) {
        return;
    }
    std::thread([deadline]() {
        while (ggml_time_us() < deadline) {
            if (server_shutdown_done()) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (server_shutdown_done()) {
            return;
        }
        SRV_WRN("shutdown: bound reached, abandoning %s\n", server_shutdown_report().c_str());
        // the log is written by its own thread: without the drain the line an abandoned stop is logged for is lost
        common_log_flush(common_log_main());
        fflush(stdout);
        fflush(stderr);
#if !defined(_WIN32)
        _exit(0);
#endif
    }).detach();
}

static int server_run_router(common_params & params, int argc, char ** argv, const server_run_opts & opts) {
    SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");
    // [shutdown-bound] the stop's clock ends here, after every object the watchdog reports on is gone
    struct shutdown_done_guard {
        ~shutdown_done_guard() { server_shutdown_finished(); }
    } shutdown_done;

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;
    server_ui_settings ui_settings;

    // the router loads no model, its context stays empty; the routes it does not proxy still need one
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // setup server instances manager
    std::optional<server_models_routes> models_routes;
    try {
        models_routes.emplace(params, argc, argv);
    } catch (const std::exception & e) {
        SRV_ERR("failed to initialize router models: %s\n", e.what());
        return 1;
    }

    // proxy handlers
    // note: routes.get_health stays the same
    routes.get_metrics                 = models_routes->proxy_get;
    routes.post_props                  = models_routes->proxy_post;
    routes.post_completions            = models_routes->proxy_post;
    routes.post_completions_oai        = models_routes->proxy_post;
    routes.post_chat_completions       = models_routes->proxy_post;
    routes.post_control                = models_routes->proxy_post;
    routes.post_responses_oai          = models_routes->proxy_post;
    routes.post_transcriptions_oai     = models_routes->proxy_post;
    routes.post_tts                    = models_routes->proxy_post;
    routes.post_speech_oai             = models_routes->proxy_post;
    routes.ws_realtime                 = models_routes->proxy_ws;
    routes.post_anthropic_messages     = models_routes->proxy_post;
    routes.post_anthropic_count_tokens = models_routes->proxy_post;
    routes.post_infill                 = models_routes->proxy_post;
    routes.post_embeddings             = models_routes->proxy_post;
    routes.post_embeddings_oai         = models_routes->proxy_post;
    routes.post_rerank                 = models_routes->proxy_post;
    routes.post_systemone              = models_routes->proxy_post;
    routes.post_tokenize               = models_routes->proxy_post;
    routes.post_detokenize             = models_routes->proxy_post;
    routes.post_apply_template         = models_routes->proxy_post;
    routes.post_chat_completions_tok   = models_routes->proxy_post;
    routes.post_responses_tok_oai      = models_routes->proxy_post;
    routes.get_lora_adapters           = models_routes->proxy_get;
    routes.post_lora_adapters          = models_routes->proxy_post;
    routes.get_slots                   = models_routes->proxy_get;
    routes.post_slots                  = models_routes->proxy_post;

    // custom routes for router
    routes.get_props                   = models_routes->get_router_props;
    routes.get_models                  = models_routes->get_router_models;

    auto register_router_routes = [&](server_http_context & ctx) {
        ctx.post("/models",               ex_wrapper(models_routes->post_router_models));
        ctx.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
        ctx.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
        ctx.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
        ctx.del ("/models",               ex_wrapper(models_routes->del_router_models));

        server_register_routes(ctx, routes);
        server_register_stream_routes(ctx,
            models_routes->router_stream_get,
            models_routes->router_streams_lookup,
            models_routes->router_stream_delete);
    };
    register_router_routes(ctx_http);

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, ui_settings, SERVER_ROLE_ROUTER)) {
        return 1;
    }

    // the service socket: the router API without an API key, plus the service routes
    std::optional<server_service> service;
    if (!params.service_sock.empty()) {
        service.emplace();
        if (!service->init(params, *models_routes, register_router_routes, ex_wrapper, []() { llama_server_terminate(); })) {
            return 1;
        }
    }

    auto clean_up = [&]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        server_shutdown_stage("clean up");
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        if (models_routes.has_value()) {
            models_routes->stopping.store(true); // maybe redundant, but just to be safe
            models_routes->models.unload_all();
        }
        if (service.has_value()) {
            service->shutdown();
        }
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    // the socket answers before /health does, so a client that saw the port up can use it
    if (service.has_value() && !service->start()) {
        clean_up();
        return 1;
    }
    ctx_http.is_ready.store(true);

    shutdown_handler = [&](int) {
        if (models_routes.has_value()) {
            // important to disconnect any SSE clients
            models_routes->stopping.store(true);
        }
        mcp_mgr.shutdown();
        if (service.has_value()) {
            service->stop();
        }
        // [shutdown-bound] a stop still waiting at its bound says what it waits on and exits
        if (!server_shutdown_begun()) {
            server_shutdown_begin(30000);
            start_shutdown_watchdog();
        }
        server_shutdown_stop_requests();
        ctx_http.stop();
    };

    try {
        models_routes->models.load_startup_models();
    } catch (const std::exception & e) {
        SRV_ERR("failed to load models on startup: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (!params.models_preset_hf.empty()) {
        SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
        SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
    }

    if (service.has_value()) {
        try {
            service->write_lock(ctx_http, argc, argv);
        } catch (const std::exception & e) {
            SRV_ERR("failed to write the service lock file: %s\n", e.what());
            ctx_http.stop();
            ctx_http.join();
            clean_up();
            return 1;
        }
    }

    ctx_http.join(); // keep the main thread alive

    // when the HTTP server stops, clean up and exit
    clean_up();

    return 0;
}

//
// instance
//

static int server_run_instance(common_params & params, server_role & role, common_models_handler & models_handler, const server_run_opts & opts) {
    // [shutdown-bound] the stop's clock ends here, after every object the watchdog reports on is gone
    struct shutdown_done_guard {
        ~shutdown_done_guard() { server_shutdown_finished(); }
    } shutdown_done;
    // a router child reports its state to the router, a single-model server to its own /models/sse clients
    const bool managed = role.is_managed_by_router();
    const std::string model_name = server_get_model_name(params);
    server_models_sse sse(/* replay_last */ true);
    std::atomic<bool> sse_stopping = false;

    auto notify = [&](const std::string & event, const json & data = nullptr) {
        if (!managed) {
            sse.notify(event, model_name, data);
        }
    };
    auto notify_status = [&](server_model_status status, json data = json::object()) {
        data["status"] = server_model_status_to_string(status);
        notify("status_change", data);
    };

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;
    server_ui_settings ui_settings;

    // struct that contains llama context and inference
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // [ingest] receive rings and the conversation table, before the chat routes are registered
    ingest_init(params);

    server_register_routes(ctx_http, routes);
    server_register_stream_routes(ctx_http,
        server_stream_make_get_handler(),
        server_stream_make_lookup_handler(),
        server_stream_make_delete_handler());
    if (!managed) {
        ctx_http.get("/models/sse", ex_wrapper(sse.make_handler([&sse_stopping]() {
            return sse_stopping.load(std::memory_order_relaxed);
        })));
    }

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, ui_settings, SERVER_ROLE_INSTANCE)) {
        return 1;
    }

    // setup clean up function, to be called before exit
    auto clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &sse_stopping]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // [shutdown-bound] the stop has one clock: the flush writes what it can before it, and past it the waits
        // give up and say what they left behind instead of waiting for the supervisor's SIGKILL
        static const int64_t shutdown_ms = [] {
            const char * v = std::getenv("LLAMA_SERVER_SHUTDOWN_SECONDS");
            if (v != nullptr && *v != '\0') {
                return (int64_t) std::atoll(v) * 1000;
            }
            return (int64_t) 30000;
        }();
        server_shutdown_begin(shutdown_ms);
        start_shutdown_watchdog();
        server_shutdown_stop_requests();
        server_shutdown_stage("flush");
        // a sleeping server must not be woken on the way out: the wake loads the model, and a stop that spends
        // minutes loading the model it is about to free is a stop the supervisor kills
        ctx_server.begin_shutdown();
        // first, while the llama_context and backend are still up: the destructor runs after
        // llama_backend_free() below, and not at all when killed during shutdown (router children)
        const int64_t t_flush_ms = ggml_time_ms();
        ctx_server.flush_prompt_cache();
        server_shutdown_stage("drain");
        ctx_server.drain_flushed(ggml_time_ms() - t_flush_ms, ctx_http.n_drain_refused.load());
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_shutdown_stage("session gc");
        server_stream_session_manager_stop();
        sse_stopping.store(true); // disconnect the SSE clients
        server_shutdown_stage("stop http");
        ctx_http.stop();
        ctx_server.terminate();
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    // set before the model loads: a stop request during loading makes start_loop() return at once
    shutdown_handler = [&](int) {
        // [drain] live: the loop ends the stop itself once the requests in flight are done. The router kills a
        // child after its own stop timeout, and llama-cli handles its signals itself: neither drains
        const bool drains = opts.install_signal_handlers && !managed && ctx_server.drain_begin(params.drain_ms);
        // every POST from here on is refused at once; one that got through before is refused by the loop
        ctx_http.draining.store(drains);
        if (drains) {
            return;
        }
        sse_stopping.store(true);
        mcp_mgr.shutdown();
        // [shutdown-bound] a handler waiting on a peer or on room stops with the server, not when its client leaves
        server_shutdown_stop_requests();
        // this will unblock start_loop()
        ctx_server.terminate();
    };

    // start the HTTP server before downloading and loading the model to be able to serve /health and /models/sse requests
    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    // -hf / docker: download if needed and resolve the local path; a router child relays the transfer to the router, a single-model server to its own SSE clients
    if (opts.resolve_model) {
        json progress = json::object(); // url -> {done, total}, empty when nothing was downloaded
        server_download_progress dl;
        dl.on_progress = [&](const common_download_progress & p) {
            if (p.total == 0) {
                return; // not started yet, or found in the cache
            }
            progress[p.url] = {
                {"done",  p.downloaded},
                {"total", p.total},
            };
            if (managed) {
                server_notify_download_progress(role, p);
            } else {
                notify("download_progress", {{"progress", progress}});
            }
        };
        try {
            common_models_handler_apply(models_handler, params, &dl);
            if (!progress.empty()) {
                if (managed) {
                    // the router ends the download feed, the instance keeps loading the model
                    server_notify_download_result(role, true);
                } else {
                    notify("download_finished");
                }
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            if (managed) {
                // unconditional: the router client must see the result even when no file was downloaded yet
                server_notify_download_result(role, false);
            }
            notify("download_failed");
            notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
            clean_up();
            ctx_http.join();
            return 1;
        }
    }

    // setup communication child --> router, or to the SSE clients
    ctx_server.set_state_callback([&](server_state state, json payload) {
        if (managed) {
            role.notify_to_router(server_state_to_str(state), payload);
            return;
        }
        switch (state) {
            case SERVER_STATE_LOADING:  notify_status(SERVER_MODEL_STATUS_LOADING, {{"progress", payload}}); break;
            case SERVER_STATE_READY:    notify_status(SERVER_MODEL_STATUS_LOADED);                           break; // wakeup from sleeping
            case SERVER_STATE_SLEEPING: notify_status(SERVER_MODEL_STATUS_SLEEPING);                         break;
            default:                                                                                         break;
        }
    });

    notify_status(SERVER_MODEL_STATUS_LOADING);

    if (!ctx_server.load_model(params)) {
        notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
        clean_up();
        ctx_http.join();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);

    SRV_INF("%s", "model loaded\n");

    json info = routes.get_model_info();
    json memory;
    if (const auto * ll_ctx = ctx_server.get_llama_context()) {
        memory = server_model_memory(llama_n_ctx(ll_ctx), common_memory_breakdown_rows(ll_ctx)).to_json();
    }

    {
        json data = {{"info", info}};
        if (!memory.is_null()) {
            data["memory"] = memory;
        }
        notify_status(SERVER_MODEL_STATUS_LOADED, data);
    }

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    // optionally, notify router server that this instance is ready
    std::thread monitor_thread;
    if (managed) {
        monitor_thread = role.setup(shutdown_handler);
        // the router tracks device memory from these reports
        if (!memory.is_null()) {
            info["memory"] = memory;
        }
        role.notify_to_router(server_state_to_str(SERVER_STATE_READY), info);
    }

    // this call blocks the main thread until queue_tasks.terminate() is called
    ctx_server.start_loop();

    clean_up();
    server_shutdown_stage("join http workers");
    ctx_http.join();
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }

    auto * ll_ctx = ctx_server.get_llama_context();
    if (ll_ctx != nullptr) {
        common_memory_breakdown_print(ll_ctx);
    }

    server_shutdown_stage("free the context");
    return 0;
}

//
// entry points
//

static int server_run(common_params & params, int argc, char ** argv, server_role & role, const server_run_opts & opts) {
    common_models_handler models_handler;

    // -hf may name a preset repo, which makes this a router: settle that before deciding the role
    if (opts.resolve_model && !params.model.hf_repo.empty()) {
        try {
            models_handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
            if (common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    const server_role_type role_type = server_role_detect(params, role);

    // only an instance loads a model; the others must not touch the GPU, so skip the
    // device enumeration for them and the CUDA primary context stays uncreated
    common_params_print_info(params, role_type == SERVER_ROLE_INSTANCE);

    if (!server_prepare_params(params, role_type)) {
        return 1;
    }

    switch (role_type) {
        case SERVER_ROLE_DOWNLOAD: return server_run_download(params, role);
        case SERVER_ROLE_MEASURE:  return server_run_measure(params, role, models_handler);
        case SERVER_ROLE_ROUTER:   return server_run_router(params, argc, argv, opts);
        case SERVER_ROLE_INSTANCE: return server_run_instance(params, role, models_handler, opts);
    }

    GGML_ABORT("invalid server role");
}

int llama_server(int argc, char ** argv) {
    server_role role;

    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if a child (MCP server, tools runtime) exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

    // own arguments required by this example
    common_params params;

    common_init();

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    server_stream_session_manager_start();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

#if defined(__GLIBC__)
    // [malloc-arena-max] before any thread of this process mallocs: glibc hands a thread that mallocs while every
    // arena is busy an arena of its own, and an arena keeps its high-water mark for the life of the process
    {
        const int n = params.malloc_arena_max >= 0 ? params.malloc_arena_max : (params.mem_static ? 8 : 0);
        if (n > 0) {
            mallopt(M_ARENA_MAX, n);
            SRV_INF("glibc arenas: at most %d (mallopt M_ARENA_MAX)\n", n);
        }
    }
    // [malloc-mmap] glibc raises its mmap threshold to the size of a block it just freed, up to 32 MiB, and keeps it
    // there: from then on a block of that size is cut out of an arena, which only gives back its top
    {
        const int kib = params.malloc_mmap_kib >= 0 ? params.malloc_mmap_kib : (params.mem_static ? 256 : 0);
        if (kib > 0) {
            mallopt(M_MMAP_THRESHOLD, kib << 10);
            mallopt(M_TRIM_THRESHOLD, 128 << 10);
            SRV_INF("glibc mmap threshold: %d KiB (mallopt M_MMAP_THRESHOLD, trim at 128 KiB)\n", kib);
        }
    }
#endif

    // [near-superseded] the dry run: what the startup scan would reap from the directories given, read-only, before
    // a model is loaded and before anything of the tier is opened. No unlink, no rename, no pack store
    if (params.cache_near_superseded_report) {
        // the directories a replica indexes: its own pool, or the one --slot-save-path names
        std::vector<std::string> dirs = params.cache_dirs;

        if (dirs.empty() && !params.slot_save_path.empty()) {
            dirs.push_back(params.slot_save_path);
        }

        const auto report = l2_report_near_superseded(dirs, params.cache_near_superseded_pct,
                params.cache_near_superseded_min_tokens);

        size_t files = 0, bytes = 0, reap_files = 0, reap_bytes = 0, media = 0;

        for (const auto & d : report) {
            SRV_INF(" - L2: %s: %zu record(s), %.3f GiB | superseded: %zu exact (%.3f GiB), %zu near (%.3f GiB) "
                    "| reaped: %zu (%.3f GiB) | kept for their images: %zu | unreadable: %zu\n",
                    d.dir.c_str(), d.files, d.bytes / (1024.0 * 1024.0 * 1024.0),
                    d.exact_files, d.exact_bytes / (1024.0 * 1024.0 * 1024.0),
                    d.near_files, d.near_bytes / (1024.0 * 1024.0 * 1024.0),
                    d.reap_files, d.reap_bytes / (1024.0 * 1024.0 * 1024.0), d.media_files, d.unreadable);

            files      += d.files;
            bytes      += d.bytes;
            reap_files += d.reap_files;
            reap_bytes += d.reap_bytes;
            media      += d.media_files;
        }

        SRV_INF(" - L2: %zu record(s), %.3f GiB: a reap at --cache-tier-near-superseded %d (floor %d tokens) would take "
                "%zu file(s), %.3f GiB; %zu kept because an image inside the shared span differs\n",
                files, bytes / (1024.0 * 1024.0 * 1024.0), params.cache_near_superseded_pct,
                params.cache_near_superseded_min_tokens, reap_files, reap_bytes / (1024.0 * 1024.0 * 1024.0), media);

        common_log_flush(common_log_main());
        return 0;
    }

    SRV_INF("%s", "initializing ...\n");

    llama_backend_init();
    llama_numa_init(params.numa);

    const int result = server_run(params, argc, argv, role, server_run_opts{});
    common_log_flush(common_log_main());
    return result;
}

int llama_server(common_params & params, int argc, char ** argv) {
    // embedded in llama-cli: it handles the signals, and the model is resolved already
    server_run_opts opts;
    opts.install_signal_handlers = false;
    opts.resolve_model           = false;

    server_role role;
    return server_run(params, argc, argv, role, opts);
}

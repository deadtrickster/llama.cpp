#include <limits>
#include "server-task.h"

#include "build-info.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"

#include <sstream>
#include <condition_variable>
#include <mutex>
#include <deque>
#include <algorithm>
#include <csignal>
#include <unistd.h>
#include <fcntl.h>
#include <system_error>
#include <filesystem>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <chrono>
#include <thread>

//
// task_params
//

json task_params::format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const {
    json data = json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

json task_params::to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(common_sampler_type_to_str(sampler));
    }

    json lora = json::array();
    for (auto & it : this->lora) {
        lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        return json {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"adaptive_target",           sampling.adaptive_target},
            {"adaptive_decay",            sampling.adaptive_decay},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // TODO: deduplicate?
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               common_chat_format_name(chat_parser_params.format)},
            {"reasoning_format",          common_reasoning_format_name(chat_parser_params.reasoning_format)},
            {"reasoning_in_content",      chat_parser_params.reasoning_in_content},
            {"generation_prompt",         chat_parser_params.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         common_speculative_type_name_str(speculative.types)},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"lora",                      lora},
        };
    }

    auto grammar_triggers = json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }

    return json {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"adaptive_target",           sampling.adaptive_target},
        {"adaptive_decay",            sampling.adaptive_decay},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // TODO: deduplicate?
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               common_chat_format_name(chat_parser_params.format)},
        {"reasoning_format",          common_reasoning_format_name(chat_parser_params.reasoning_format)},
        {"reasoning_in_content",      chat_parser_params.reasoning_in_content},
        {"generation_prompt",         chat_parser_params.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         common_speculative_type_name_str(speculative.types)},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"lora",                      lora},
    };
}

//
// task_result_state
//
task_result_state::task_result_state(const common_chat_parser_params & chat_parser_params)
    : chat_parser_params(chat_parser_params)
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
    if (chat_parser_params.is_continuation && !chat_parser_params.echo) {
        // initialize chat_msg to avoid emitting a delta containing the assistant prefill
        chat_msg = common_chat_parse("", true, chat_parser_params);
    }
}

common_chat_msg task_result_state::update_chat_msg(
        const std::string & text_added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    generated_text += text_added;
    auto msg_prv_copy = chat_msg;
    //SRV_DBG("Parsing chat message: %s\n", generated_text.c_str());
    auto new_msg = common_chat_parse(
        generated_text,
        is_partial,
        chat_parser_params);
    if (!new_msg.empty()) {
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        auto all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg);

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//
// result_prompt_progress
//
json result_prompt_progress::to_json() const {
    return json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:   return "eos";
        case STOP_TYPE_WORD:  return "word";
        case STOP_TYPE_LIMIT: return "limit";
        default:              return "none";
    }
}

//
// completion_token_output
//

json completion_token_output::to_json(bool post_sampling_probs) const {
    json probs_for_token = json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(validate_utf8(txt));
        probs_for_token.push_back(json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

json completion_token_output::probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs) {
    json out = json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(validate_utf8(txt));
        out.push_back(json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.to_json(post_sampling_probs)
            },
        });
    }
    return out;
}

float completion_token_output::logarithm(float x) {
    // the JSON library converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> completion_token_output::str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
json server_task_result_cmpl_final::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return stream ? to_json_oaicompat_chat_stream() : to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return stream ? to_json_oaicompat_resp_stream() : to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return stream ? to_json_anthropic_stream() : to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_final::to_json_non_oaicompat() {
    json res = json {
        {"index",               index},
        {"content",             content},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             stats.to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : json_get_nested_values(response_fields, res);
}

json server_task_result_cmpl_final::usage_json_oaicompat() {
    return json {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
}

json server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    json finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = "stop";
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content;
    }
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    json res = json {
        {"choices",            json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json deltas = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", json::array({
            json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              usage_json_oaicompat()},
        });
    }

    if (stats.is_set()) {
        deltas.back()["timings"] = stats.to_json();
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = to_json_non_oaicompat();
    }

    return deltas;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content;
    }

    std::vector<json> output;

    if (msg.reasoning_content != "") {
        output.push_back(json {
            {"id",      "rs_" + random_string()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + random_string()},
            {"role",   msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at", t},
        {"created_at",   t},
        {"id",           oai_resp_id},
        {"model",        oaicompat_model},
        {"object",       "response"},
        {"output",       output},
        {"status",       "completed"},
        {"usage",        json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    std::vector<json> server_sent_events;
    std::vector<json> output;

    if (oaicompat_msg.reasoning_content != "") {
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"text",    oaicompat_msg.content}
            }}
        });

        const json content_part = {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        oaicompat_msg.content}
        };

        server_sent_events.push_back(json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", "response.completed"},
        {"data", json {
            {"type", "response.completed"},
            {"response", json {
                {"id",         oai_resp_id},
                {"object",     "response"},
                {"created_at", t},
                {"status",     "completed"},
                {"model",      oaicompat_model},
                {"output",     output},
                {"usage",      json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (stats.is_set()) {
        server_sent_events.back().at("data")["timings"] = stats.to_json();
    }

    return server_sent_events;
}

json server_task_result_cmpl_final::to_json_oaicompat_asr() {
    json event = json {
        {"type",  "transcript.text.done"},
        {"text",  oaicompat_msg.content},
        {"usage", json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

json server_task_result_cmpl_final::to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    json content_blocks = json::array();

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    return res;
}

json server_task_result_cmpl_final::to_json_anthropic_stream() {
    json events = json::array();

    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    bool thinking_block_started = false;
    bool text_block_started     = false;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

//
// server_task_result_cmpl_partial
//
void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

json server_task_result_cmpl_partial::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_partial::to_json_non_oaicompat() {
    // non-OAI-compat JSON
    json res = json {
        {"index",            index},
        {"content",          content},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }

    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    json choices;

    std::vector<json> deltas;
    auto add_delta = [&](const json & delta) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        GGML_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = json {
                {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (stats.is_set()) {
            last_json["timings"] = stats.to_json();
        }
        if (is_progress) {
            last_json["prompt_progress"] = progress.to_json();
        }
    }

    return deltas;
}

json server_task_result_cmpl_partial::to_json_oaicompat_resp() {
    std::vector<json> events;

    if (!oai_resp_created) {
        events.push_back(json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"item", json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           json::array()},
                            {"type",              "reasoning"},
                            {"content",           json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(json {
                {"event", "response.reasoning_text.delta"},
                {"data", json {
                    {"type",    "response.reasoning_text.delta"},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"item", json {
                            {"content", json::array()},
                            {"id",      oai_resp_message_id},
                            {"role",    "assistant"},
                            {"status",  "in_progress"},
                            {"type",    "message"},
                        }},
                    }},
                });
                events.push_back(json {
                    {"event", "response.content_part.added"},
                    {"data", json {
                        {"type",    "response.content_part.added"},
                        {"item_id", oai_resp_message_id},
                        {"part", json {
                            {"type", "output_text"},
                            {"text", ""},
                        }},
                    }},
                });
                text_block_started = true;
            }
            events.push_back(json {
                {"event", "response.output_text.delta"},
                {"data", json {
                    {"type",    "response.output_text.delta"},
                    {"item_id", oai_resp_message_id},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"item", json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(json {
                {"event", "response.function_call_arguments.delta"},
                {"data", json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                }},
            });
        }
    }

    if (!events.empty()) {
        json & data = events.back().at("data");
        if (stats.is_set()) {
            data["timings"] = stats.to_json();
        }
        if (is_progress) {
            data["prompt_progress"] = progress.to_json();
        }
    }

    return events;
}

json server_task_result_cmpl_partial::to_json_oaicompat_asr() {
    json event = json {
        {"type", "transcript.text.delta"},
        {"delta", content},
    };
    return event;
}

json server_task_result_cmpl_partial::to_json_anthropic() {
    json events = json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
json server_task_result_embd::to_json() {
    return res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : to_json_non_oaicompat();
}

json server_task_result_embd::to_json_non_oaicompat() {
    return json {
        {"index",     index},
        {"embedding", embedding},
    };
}

json server_task_result_embd::to_json_oaicompat() {
    return json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
json server_task_result_error::to_json() {
    json res = format_error_response(err_msg, err_type);
    if (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
json server_task_result_slots::to_json() {
    return slots_data;
}

json server_task_result_metrics::to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return json{};
}

// metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
std::string server_task_result_metrics::to_metrics() {
    const std::vector<metric_item> counters = {
        {
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            (double) metrics.prompt.count
        }, {
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            (double) metrics.n_prompt_cached
        }, {
            "prompt_seconds_total",
            "Total time spent processing prompts",
            metrics.prompt.time / 1.e6
        }, {
            "tokens_predicted_total",
            "Number of generation tokens processed",
            (double) metrics.predict.count
        }, {
            "tokens_predicted_seconds_total",
            "Total time spent generating tokens",
            metrics.predict.time / 1.e6
        }, {
            "n_decode_total",
            "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
            (double) metrics.n_decode
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens generated",
            (double) metrics.n_draft_tokens
        }, {
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target model",
            (double) metrics.n_draft_accepted
        }, {
            "spec_decode_num_drafts_total",
            "Speculative: Total speculative decoding verification steps",
            (double) metrics.n_draft_verif_steps
        },
    };

    const std::vector<metric_item> gauges = {
        {
            "prompt_tokens_seconds",
            "Average prompt throughput in tokens/s",
            metrics.prompt_bucket.n_per_second()
        }, {
            "predicted_tokens_seconds",
            "Average generation throughput in tokens/s",
            metrics.predict_bucket.n_per_second()
        }, {
            "requests_processing",
            "Number of requests processing",
            (double) n_processing_slots
        }, {
            "requests_deferred",
            "Number of requests deferred",
            (double) n_tasks_deferred
        }, {
            "n_busy_slots_per_decode",
            "Average number of busy slots per llama_decode() call",
            (double) metrics.n_busy_slots / std::max((double) metrics.n_decode, 1.0)
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << item.value       << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    // labeled counter: one time series per draft position
    if (!metrics.n_accepted_per_pos.empty()) {
        prometheus << "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
                      " Accepted tokens per draft position\n"
                   << "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n";
        for (size_t i = 0; i < metrics.n_accepted_per_pos.size(); i++) {
            prometheus << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\""
                       << i << "\"} " << metrics.n_accepted_per_pos[i] << "\n";
        }
    }

    return prometheus.str();
}

//
// server_task_result_slot_save_load
//
json server_task_result_slot_save_load::to_json() {
    if (is_save) {
        return json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
json server_task_result_slot_erase::to_json() {
    return json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_get_lora
//

json server_task_result_get_lora::to_json() {
    json result = json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & lora = loras[i];
        json entry = {
            {"id",            i},
            {"path",          lora.info.path},
            {"scale",         lora.info.scale},
            {"task_name",     lora.info.task_name},
            {"prompt_prefix", lora.info.prompt_prefix},
        };
        if (!lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

json server_task_result_apply_lora::to_json() {
    return json {{ "success", true }};
}

//
// server_prompt_cache
//
// [l2-spill] level-2 (disk) tier: evicted entries spill to disk instead of
// being destroyed. Only the bulk buffers go out; tokens and checkpoint metadata
// stay in RAM, so prefix matching in load() never touches the disk.
static const uint32_t L2_SPILL_MAGIC   = 0x4C325350; // "L2SP"

// [l2-header] version 2 puts a self-describing header in front of the bulk:
//
//   u32 magic, u32 version
//   u64 header_bytes             -- size of everything below, so a reader can seek past it
//     u64 n_bytes + bytes        -- server_tokens::serialize()
//     u32 n_ckpt
//     per checkpoint: i64 n_tokens, i32 id_task, i32 pos_min, i32 pos_max
//   <bulk section>               -- unchanged: data.main, data.drft, n_ckpt,
//                                   then per checkpoint data_tgt/data_dft/data_spec
//
// The header is what identifies an entry, and it is first and length-prefixed so
// that indexing a directory reads a few KB per file instead of the gigabytes of
// KV state behind it. Version 1 files have no header and are ignored, not deleted.
static const uint32_t L2_SPILL_VERSION = 3; // v3 adds the deep_reuse flag to the header

template <typename V>
static void l2_write_vec(std::ostream & f, const V & v) {
    const uint64_t n = v.size();
    f.write(reinterpret_cast<const char *>(&n), sizeof(n));
    if (n > 0) {
        f.write(reinterpret_cast<const char *>(v.data()), n);
    }
}

template <typename V>
static bool l2_read_vec(std::ifstream & f, V & v) {
    uint64_t n = 0;
    if (!f.read(reinterpret_cast<char *>(&n), sizeof(n))) {
        return false;
    }
    v.resize(n);
    if (n > 0 && !f.read(reinterpret_cast<char *>(v.data()), n)) {
        return false;
    }
    return true;
}

// [l2-header] append-only writer for the fixed-size header section. The header
// is built in memory first so its length is known before anything is written.
struct l2_header_writer {
    std::vector<char> buf;

    template <typename T>
    void put(const T & v) {
        const char * p = reinterpret_cast<const char *>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    void put_bytes(const void * p, size_t n) {
        const uint64_t n64 = n;
        put(n64);
        const char * c = static_cast<const char *>(p);
        buf.insert(buf.end(), c, c + n);
    }
};

// [l2-header] cursor over a header section that has already been read into RAM.
struct l2_header_reader {
    const char * p   = nullptr;
    const char * end = nullptr;

    l2_header_reader(const std::vector<char> & b) : p(b.data()), end(b.data() + b.size()) {}

    template <typename T>
    bool get(T & v) {
        if ((size_t)(end - p) < sizeof(T)) {
            return false;
        }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return true;
    }

    bool get_bytes(std::vector<char> & v) {
        uint64_t n = 0;
        if (!get(n) || (uint64_t)(end - p) < n) {
            return false;
        }
        v.assign(p, p + n);
        p += n;
        return true;
    }
};

// [l2-header] the part of an entry that identifies it: the prompt tokens plus the
// position metadata of each checkpoint. Everything here is cheap to read; the KV
// bulk that follows it in the file is not.
struct l2_spill_index_entry {
    server_tokens tokens;
    std::list<common_prompt_checkpoint> checkpoints; // position metadata only, data_* empty
    bool deep_reuse = false; // [deep-reuse] persisted so granularity survives a restart
};

// [l2-header] serialize the identifying part of an entry
static void l2_write_header(std::ostream & f, const server_prompt_cache_state & state, const std::vector<char> & packed) {
    l2_header_writer w;

    w.put_bytes(packed.data(), packed.size());

    const uint32_t n_ckpt = (uint32_t) state.prompt.checkpoints.size();
    w.put(n_ckpt);
    for (const auto & c : state.prompt.checkpoints) {
        w.put((int64_t)   c.n_tokens);
        w.put((int32_t)   c.id_task);
        w.put((llama_pos) c.pos_min);
        w.put((llama_pos) c.pos_max);
    }

    // [deep-reuse] one flag byte, after the checkpoint metadata
    w.put((uint8_t) (state.prompt.deep_reuse ? 1 : 0));

    const uint64_t header_bytes = w.buf.size();
    f.write(reinterpret_cast<const char *>(&header_bytes), sizeof(header_bytes));
    f.write(w.buf.data(), w.buf.size());
}

// [l2-header] read magic + version + header section from an open file, leaving the
// stream positioned at the first byte of the bulk. `out` may be null when the
// caller only needs to skip the header.
static bool l2_read_header(std::ifstream & f, const std::string & path, bool has_mtmd, l2_spill_index_entry * out) {
    uint32_t magic = 0, version = 0;
    if (!f.read(reinterpret_cast<char *>(&magic),   sizeof(magic)) ||
        !f.read(reinterpret_cast<char *>(&version), sizeof(version)) ||
        magic != L2_SPILL_MAGIC) {
        SRV_WRN(" - L2: bad header in %s\n", path.c_str());
        return false;
    }

    if (version < 2 || version > L2_SPILL_VERSION) {
        // not ours to interpret and not ours to delete
        SRV_WRN(" - L2: %s has format version %u, expected 2..%u - ignoring the file\n",
                path.c_str(), version, L2_SPILL_VERSION);
        return false;
    }

    uint64_t header_bytes = 0;
    if (!f.read(reinterpret_cast<char *>(&header_bytes), sizeof(header_bytes))) {
        SRV_WRN(" - L2: truncated header in %s\n", path.c_str());
        return false;
    }

    if (out == nullptr) {
        f.seekg((std::streamoff) header_bytes, std::ios::cur);
        return f.good();
    }

    std::vector<char> hdr(header_bytes);
    if (header_bytes > 0 && !f.read(hdr.data(), header_bytes)) {
        SRV_WRN(" - L2: truncated header in %s\n", path.c_str());
        return false;
    }

    l2_header_reader r(hdr);

    std::vector<char> packed;
    if (!r.get_bytes(packed) || packed.size() % sizeof(llama_token) != 0) {
        SRV_WRN(" - L2: malformed token section in %s\n", path.c_str());
        return false;
    }

    llama_tokens packed_tok(packed.size() / sizeof(llama_token));
    if (!packed.empty()) {
        std::memcpy(packed_tok.data(), packed.data(), packed.size());
    }

    try {
        out->tokens = server_tokens::deserialize(packed_tok, has_mtmd);
    } catch (const std::exception & err) {
        SRV_WRN(" - L2: cannot restore prompt tokens from %s (%s)\n", path.c_str(), err.what());
        return false;
    }

    uint32_t n_ckpt = 0;
    if (!r.get(n_ckpt)) {
        SRV_WRN(" - L2: malformed checkpoint section in %s\n", path.c_str());
        return false;
    }

    for (uint32_t i = 0; i < n_ckpt; ++i) {
        int64_t   n_tokens = 0;
        int32_t   id_task  = -1;
        llama_pos pos_min  = 0;
        llama_pos pos_max  = 0;

        if (!r.get(n_tokens) || !r.get(id_task) || !r.get(pos_min) || !r.get(pos_max)) {
            SRV_WRN(" - L2: malformed checkpoint section in %s\n", path.c_str());
            return false;
        }

        common_prompt_checkpoint c;
        c.n_tokens = n_tokens;
        c.id_task  = id_task;
        c.pos_min  = pos_min;
        c.pos_max  = pos_max;

        out->checkpoints.push_back(std::move(c));
    }

    // [deep-reuse] v2 files predate the flag; default false for them.
    if (version >= 3) {
        uint8_t dr = 0;
        if (!r.get(dr)) {
            SRV_WRN(" - L2: malformed deep_reuse flag in %s\n", path.c_str());
            return false;
        }
        out->deep_reuse = dr != 0;
    }

    return true;
}

// [l2-name] FNV-1a over a byte range. Used for both the model fingerprint and the
// per-prompt part of a spill file name, so the two are computed the same way.
static uint64_t l2_hash(const void * data, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static std::string l2_hex64(uint64_t h) {
    char buf[17];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) h);
    return buf;
}

// [l2-name] Spill files outlive the process that wrote them, so the name has to
// be reproducible by a successor and has to say which model the KV inside belongs
// to. Restoring one model's KV into another passes every size check the loader
// makes and then produces silent garbage, so the model key is a correctness
// device, not a naming convenience.
//
//   l2p-<model_key>-<n_tokens>-<hash of the serialized tokens>.spill
//
// The `l2p-` prefix separates these from the `l2-<pid>-<seq>.spill` scratch files
// written by earlier versions, which are still swept as orphans.
static const char * L2_SPILL_PREFIX = "l2p-";

static std::string l2_spill_name(const std::string & model_key, int n_tokens, const std::vector<char> & packed) {
    return std::string(L2_SPILL_PREFIX) + model_key
         + "-" + std::to_string(n_tokens)
         + "-" + l2_hex64(l2_hash(packed.data(), packed.size()))
         + ".spill";
}

// [l2-fadvise] Spill files are cold by construction: written once, read back at
// most once, and unlinked on restore. Leaving them in the page cache charges this
// process's cgroup for every byte it has ever spilled - 505 GiB on disk here -
// which is what made systemd report a 164 GB "memory peak" while the cache itself
// held 72 GiB. That cache is reclaimable, so it is not what triggers an OOM, but
// it hides the number that is and it competes with the mlocked state buffers.
//
// DONTNEED only drops CLEAN pages, so a write has to be flushed first. fsync of a
// multi-GiB spill costs real time (the "9 GB/s" in the spill log is the memcpy
// into page cache, not the write to NVMe), and on the eviction path that latency
// lands inside a request. It is paid deliberately: the alternative is letting the
// dirty pages accumulate against vm.dirty_ratio, which is 20% of RAM here.
//
// Linux-only; a no-op everywhere else.
static void l2_drop_page_cache(const std::string & path, bool flush_first) {
#if defined(__linux__)
    const int fd = open(path.c_str(), flush_first ? O_WRONLY : O_RDONLY);
    if (fd < 0) {
        return;
    }
    if (flush_first) {
        fsync(fd);
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
#else
    (void) path;
    (void) flush_first;
#endif
}

// [l2-spill] least-recently-used entry satisfying `pred`, or end().
template <typename Pred>
static std::list<server_prompt_cache_state>::iterator lru_find(
        std::list<server_prompt_cache_state> & states, Pred pred) {
    auto best = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (!pred(*it)) {
            continue;
        }
        if (best == states.end() || it->t_last_used < best->t_last_used) {
            best = it;
        }
    }
    return best;
}

// [deep-reuse] like lru_find over the resident entries, but prefers the least-
// recently-used INACTIVE entry (older than active_seconds) before touching any
// active one. Used when RAM pressure forces a spill, so a busy conversation is
// not moved to disk while an idle one still holds RAM.
static std::list<server_prompt_cache_state>::iterator lru_find_inactive_first(
        std::list<server_prompt_cache_state> & states, int64_t active_seconds) {
    const int64_t now       = ggml_time_us();
    const int64_t threshold = active_seconds * 1000000;

    auto best = states.end();

    // pass 1: the LRU resident entry that is already inactive
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (!it->resident || it->writing) {
            continue;
        }
        if (active_seconds > 0 && now - it->t_last_used <= threshold) {
            continue;
        }
        if (best == states.end() || it->t_last_used < best->t_last_used) {
            best = it;
        }
    }
    if (best != states.end()) {
        return best;
    }

    // pass 2: the LRU resident entry, active or not
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (!it->resident || it->writing) {
            continue;
        }
        if (best == states.end() || it->t_last_used < best->t_last_used) {
            best = it;
        }
    }
    return best;
}

size_t server_prompt_cache::disk_size() const {
    size_t res = 0;
    for (const auto & state : states) {
        if (state.spilled()) {
            res += state.spill_bytes;
        }
    }
    return res;
}

// [cache-ladder] Shed one rung of fidelity from `state`, freeing RAM without
// making the entry unusable. Returns false once nothing is left to shed, which
// is the caller's signal to spill it instead.
//
// Every rung costs time on a later restore and none costs correctness: a thinned
// entry rolls back to a coarser point, a skeletal one reprocesses from the start
// of the conversation, and one without draft state decodes at the unaccelerated
// rate until MTP warms up again.
bool server_prompt_cache::degrade(server_prompt_cache_state & state) {
    if (!state.can_degrade()) {
        return false;
    }

    const size_t before = state.size();
    const int    from   = state.degrade_level;

    switch (state.degrade_level) {
        case 0:
            {
                // [deep-reuse] thin: drop the middle checkpoints, keep the newest
                // (a near-tip rollback lands there) and the oldest (a deep anchor
                // still lets a rollback reach far back without reprocessing from 0).
                // The pinned ones stay too: a divergence point and the last turn
                // starts are where the next prompt of this conversation lands.
                // Measured 2026-09-17: a pinned checkpoint at 103,866 was dropped
                // here, and the retry that diverged exactly there re-prefilled
                // 12.3k tokens from 101,544.
                auto & ckpts = state.prompt.checkpoints;
                if (ckpts.size() > 2) {
                    for (auto it = std::next(ckpts.begin()); it != std::prev(ckpts.end()); ) {
                        it = (it->pinned || it->turn_start) ? std::next(it) : ckpts.erase(it);
                    }
                }
            } break;
        case 1:
            {
                // drop the oldest anchor too, keeping only the newest checkpoint and
                // the pinned ones: the conversation is still restorable near the tip
                // and at its turn boundaries, and anything older reprocesses from
                // the start.
                auto & ckpts = state.prompt.checkpoints;
                if (ckpts.size() > 1) {
                    for (auto it = ckpts.begin(); it != std::prev(ckpts.end()); ) {
                        it = (it->pinned || it->turn_start) ? std::next(it) : ckpts.erase(it);
                    }
                }
            } break;
        case 2:
            state.data.drft = {};
            break;
        default:
            return false;
    }

    state.degrade_level++;

    const size_t after = state.size();
    if (after >= before) {
        // the rung had nothing to give (no checkpoints, no draft state); charge the
        // level anyway so the ladder advances instead of spinning on this entry.
        SRV_TRC(" - cache ladder: entry %d tokens at level %d -> %d freed nothing\n",
                (int) state.prompt.n_tokens(), from, state.degrade_level);
        return false;
    }

    // [l2-mirror] the file on disk holds the entry as it was mirrored - with the checkpoints or draft state
    // this rung just dropped. unspill() compares the file's checkpoint count with the entry's and refuses a
    // mismatch, so a mirrored entry that is degraded and then released came back as "checkpoint count
    // mismatch ... discarding it" and a full prefill (measured 2026-09-18: four 240k-token conversations).
    // The mirror is stale now: forget it. The next mirror pass writes the degraded entry; a release before
    // that spills it whole.
    if (state.spilled() && state.resident) {
        std::remove(state.spill_path.c_str());
        state.spill_path.clear();
        state.spill_bytes = 0;
        SRV_INF(" - cache ladder: the mirror of the degraded entry (%d tokens) is stale, dropped; it is mirrored again on the next pass\n",
                (int) state.prompt.n_tokens());
    }

    std::string kept;
    for (const auto & c : state.prompt.checkpoints) {
        kept += kept.empty() ? "" : " ";
        kept += std::to_string(c.n_tokens);
        kept += c.pinned ? "p" : c.turn_start ? "t" : "";
    }
    SRV_INF(" - cache ladder: degraded entry (%d tokens) level %d -> %d, freed %.3f MiB, now %.3f MiB; checkpoints kept at [%s]\n",
            (int) state.prompt.n_tokens(), from, state.degrade_level,
            (before - after) / (1024.0 * 1024.0), after / (1024.0 * 1024.0), kept.c_str());

    return true;
}

// [l2-async] one write to disk: the header bytes built on the server thread, and the entry's buffers
// shared with it (common_state_buf copies share their payload; a writer that changes its own copy
// detaches first, so the job always sees the bytes it was given)
struct server_prompt_cache::l2_write_job {
    uint64_t    uid = 0;
    std::string path;
    std::string header;           // magic, version, identifying header
    server_state_buf main;
    server_state_buf drft;
    std::vector<server_state_buf> ckpts; // data_tgt, data_dft, data_spec per checkpoint, in order
    size_t      bytes = 0;
    bool        release_ram = false;
    int         n_tokens = 0;
    int64_t     t_start = 0;
    int         status = 0;       // 0 in flight, 1 written, -1 failed
    std::string err;
};

void server_prompt_cache::l2_worker() {
    for (;;) {
        std::shared_ptr<l2_write_job> job;
        {
            std::unique_lock<std::mutex> lk(l2_mtx);
            l2_cv.wait(lk, [&] { return l2_stop || !l2_queue.empty(); });
            if (l2_queue.empty()) {
                return; // stopping, nothing left
            }
            job = std::move(l2_queue.front());
            l2_queue.pop_front();
        }

        std::ofstream f(job->path, std::ios::binary);
        if (!f) {
            job->status = -1;
            job->err = "cannot open for writing";
        } else {
            f.write(job->header.data(), (std::streamsize) job->header.size());
            l2_write_vec(f, job->main);
            l2_write_vec(f, job->drft);
            const uint32_t n_ckpt = (uint32_t) (job->ckpts.size() / 3);
            f.write(reinterpret_cast<const char *>(&n_ckpt), sizeof(n_ckpt));
            for (const auto & b : job->ckpts) {
                l2_write_vec(f, b);
            }
            f.flush();
            if (!f.good()) {
                job->status = -1;
                job->err = "write failed";
                f.close();
                std::remove(job->path.c_str());
            } else {
                f.close();

                // test hook: a slow disk. LLAMA_SERVER_L2_WRITE_DELAY_MS sleeps after every write, so a
                // test can see whether a write blocks the server thread
                if (const char * d = std::getenv("LLAMA_SERVER_L2_WRITE_DELAY_MS")) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(d)));
                }

                // [l2-fadvise] the bytes are on NVMe now and will not be read again unless this entry is
                // restored, so do not let them sit in the page cache
                l2_drop_page_cache(job->path, /*flush_first*/ true);
                job->status = 1;
            }
        }

        // the buffers go back with the result: the server thread decides what stays resident
        {
            std::lock_guard<std::mutex> lk(l2_mtx);
            l2_done.push_back(std::move(job));
            l2_in_flight--;
        }
        l2_cv.notify_all();
    }
}

void server_prompt_cache::l2_enqueue(std::shared_ptr<l2_write_job> job) {
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        if (!l2_thread.joinable()) {
            l2_thread = std::thread([this] { l2_worker(); });
        }
        l2_queue.push_back(std::move(job));
        l2_in_flight++;
    }
    l2_cv.notify_all();
}

void server_prompt_cache::poll_writes() {
    std::vector<std::shared_ptr<l2_write_job>> done;
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        done.swap(l2_done);
    }
    for (auto & job : done) {
        auto it = states.begin();
        for (; it != states.end(); ++it) {
            if (it->uid == job->uid) {
                break;
            }
        }
        if (it == states.end()) {
            // the entry went while its write was in flight (loaded into a slot and superseded, dropped):
            // the file is an orphan
            std::remove(job->path.c_str());
            continue;
        }
        auto & state = *it;
        state.writing = false;
        if (job->status != 1) {
            SRV_WRN(" - L2: %s for %s, the entry stays in RAM\n", job->err.c_str(), job->path.c_str());
            state.write_release = false;
            continue;
        }
        state.spill_path  = job->path;
        state.spill_bytes = job->bytes;
        if (state.write_release) {
            // release the RAM - the mapping goes back to common_state_buf's pool
            state.data.main.clear(); state.data.main.shrink_to_fit();
            state.data.drft.clear(); state.data.drft.shrink_to_fit();
            for (auto & c : state.prompt.checkpoints) {
                c.data_tgt.clear();  c.data_tgt.shrink_to_fit();
                c.data_dft.clear();  c.data_dft.shrink_to_fit();
                c.data_spec.clear(); c.data_spec.shrink_to_fit();
            }
            state.resident = false;
        }
        const double t_ms = (ggml_time_us() - job->t_start) / 1000.0;
        SRV_INF(" - L2: %s %7d tokens (%.3f MiB) in %.0f ms (%.2f GB/s) to %s\n",
                state.write_release ? "spilled" : "mirrored",
                job->n_tokens, job->bytes / (1024.0 * 1024.0), t_ms,
                (job->bytes / 1e9) / (t_ms / 1000.0), job->path.c_str());
        state.write_release = false;

        // [l2-copy] the longer snapshot of this conversation has landed: the older file it supersedes
        // goes now, never before
        release_superseded(state);
    }
}

void server_prompt_cache::wait_write(server_prompt_cache_state & state) {
    while (state.writing) {
        {
            std::unique_lock<std::mutex> lk(l2_mtx);
            l2_cv.wait(lk, [&] { return !l2_done.empty() || (l2_queue.empty() && l2_in_flight == 0); });
        }
        poll_writes();
    }
}

void server_prompt_cache::wait_writes() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(l2_mtx);
            l2_cv.wait(lk, [&] { return !l2_done.empty() || (l2_queue.empty() && l2_in_flight == 0); });
        }
        poll_writes();
        std::lock_guard<std::mutex> lk(l2_mtx);
        if (l2_queue.empty() && l2_in_flight == 0 && l2_done.empty()) {
            return;
        }
    }
}

size_t server_prompt_cache::pending_release_bytes() const {
    size_t res = 0;
    for (const auto & state : states) {
        if (state.writing && state.write_release) {
            res += state.size();
        }
    }
    return res;
}

size_t server_prompt_cache::pending_release_tokens() const {
    size_t res = 0;
    for (const auto & state : states) {
        if (state.writing && state.write_release) {
            res += state.prompt.n_tokens();
        }
    }
    return res;
}

bool server_prompt_cache::spill(server_prompt_cache_state & state, bool release_ram) {
    if (disk_dir.empty()) {
        return false;
    }

    if (state.spilled()) {
        // already on disk: an eviction that still holds the RAM copy (mirrored)
        // just drops it; a mirror has nothing left to write.
        if (release_ram && state.resident) {
            state.data.main.clear(); state.data.main.shrink_to_fit();
            state.data.drft.clear(); state.data.drft.shrink_to_fit();
            for (auto & c : state.prompt.checkpoints) {
                c.data_tgt.clear();  c.data_tgt.shrink_to_fit();
                c.data_dft.clear();  c.data_dft.shrink_to_fit();
                c.data_spec.clear(); c.data_spec.shrink_to_fit();
            }
            state.resident = false;
            return true;
        }
        return false;
    }

    if (state.writing) {
        return false; // a write is already in flight: the result arrives in poll_writes()
    }

    const size_t bytes = state.size();
    if (bytes == 0) {
        return false;
    }

    // [l2-name] the tokens are needed twice: to name the file and to write its
    // header. Serializing once also means an entry that cannot be serialized
    // (media chunks without an mmproj) is dropped before any file is created.
    std::vector<char> packed;
    try {
        packed = state.prompt.tokens.serialize();
    } catch (const std::exception & err) {
        SRV_WRN(" - L2: cannot serialize prompt tokens (%s), dropping entry instead\n", err.what());
        return false;
    }

    auto job = std::make_shared<l2_write_job>();
    job->path = disk_dir + l2_spill_name(model_key, state.prompt.n_tokens(), packed);

    // [l2-header] identify the entry before the bulk, so a reader never has to touch the KV state to find
    // out what prompt this file holds. Built here, on the server thread, from the entry as it is now.
    {
        std::ostringstream hdr(std::ios::binary);
        hdr.write(reinterpret_cast<const char *>(&L2_SPILL_MAGIC),   sizeof(L2_SPILL_MAGIC));
        hdr.write(reinterpret_cast<const char *>(&L2_SPILL_VERSION), sizeof(L2_SPILL_VERSION));
        l2_write_header(hdr, state, packed);
        job->header = hdr.str();
    }
    job->main = state.data.main;
    job->drft = state.data.drft;
    for (const auto & c : state.prompt.checkpoints) {
        job->ckpts.push_back(c.data_tgt);
        job->ckpts.push_back(c.data_dft);
        job->ckpts.push_back(c.data_spec);
    }
    if (state.uid == 0) {
        state.uid = uid_next++;
    }
    job->uid         = state.uid;
    job->bytes       = bytes;
    job->release_ram = release_ram;
    job->n_tokens    = state.prompt.n_tokens();
    job->t_start     = ggml_time_us();

    state.writing       = true;
    state.write_release = release_ram;
    l2_enqueue(std::move(job));
    return true;
}

bool server_prompt_cache::mirror(server_prompt_cache_state & state) {
    return spill(state, /*release_ram*/ false);
}

// [l2-copy] `state` is on disk now: the disk-only index entries that are earlier snapshots of the same
// conversation (a prefix of it, no RAM) have served their purpose and their files go. Called once a write
// has landed, never before - between a longer snapshot's save into RAM and its mirror, the older file is
// the only copy of the conversation a crash leaves
void server_prompt_cache::release_superseded(const server_prompt_cache_state & state) {
    for (auto it = states.begin(); it != states.end();) {
        if (&*it == &state || it->resident || !it->spilled() ||
            it->prompt.tokens.size() > state.prompt.tokens.size()) {
            ++it;
            continue;
        }
        const int len = it->prompt.tokens.get_common_prefix(state.prompt.tokens);
        if (len != (int) it->prompt.tokens.size()) {
            ++it;
            continue;
        }
        SRV_INF(" - L2: releasing a superseded snapshot of %d tokens (%.3f MiB) under the new %d-token one\n",
                (int) it->prompt.tokens.size(), it->spill_bytes / (1024.0 * 1024.0), (int) state.prompt.tokens.size());
        std::remove(it->spill_path.c_str());
        it = states.erase(it);
    }
}

bool server_prompt_cache::unspill(server_prompt_cache_state & state) {
    if (state.writing) {
        wait_write(state); // its file is being written right now: let it land
    }
    if (state.resident) {
        return true; // already in RAM (resident or mirrored), nothing to read
    }

    const int64_t t_start = ggml_time_us();

    std::ifstream f(state.spill_path, std::ios::binary);
    if (!f) {
        SRV_WRN(" - L2: cannot reopen %s\n", state.spill_path.c_str());
        return false;
    }

    // [l2-header] the identifying header is already in RAM, but it also carries the file's OWN
    // checkpoint descriptors, and those are the ground truth for the checkpoint data that follows in
    // the bulk. Read them rather than skip them - see [l2-ckpt-list] below for why.
    l2_spill_index_entry idx;
    if (!l2_read_header(f, state.spill_path, has_mtmd, &idx)) {
        return false;
    }

    if (!l2_read_vec(f, state.data.main) || !l2_read_vec(f, state.data.drft)) {
        SRV_WRN(" - L2: truncated payload in %s\n", state.spill_path.c_str());
        return false;
    }

    uint32_t n_ckpt = 0;
    if (!f.read(reinterpret_cast<char *>(&n_ckpt), sizeof(n_ckpt)) ||
        n_ckpt != (uint32_t) idx.checkpoints.size()) {
        // The header and the bulk were written from the same list in one go, so THIS disagreement is
        // the file being inconsistent with itself - a truncated or interleaved write - and not ours to
        // repair.
        SRV_WRN(" - L2: checkpoint count in bulk (%u) disagrees with the header (%zu) in %s\n",
                n_ckpt, idx.checkpoints.size(), state.spill_path.c_str());
        return false;
    }

    // [l2-ckpt-list] the file's checkpoint list, not memory's.
    //
    // The bulk stores one data triple per checkpoint IN THE ORDER OF THE LIST AT SPILL TIME, and this
    // used to read them back by position into whatever the in-memory list is NOW, refusing with
    // "checkpoint count mismatch" when the two lengths differed. They differ routinely: the cache ladder
    // thins the in-memory checkpoint list of an entry whose data is already on disk (freeing only
    // metadata - a spilled entry's data_* vectors are empty), so the list in RAM shrinks while the file
    // keeps the list it was written with. The refusal then discarded a payload that had just been read
    // back intact. Measured 2026-09-18/19: five times in one day, a 197,942-token conversation among
    // them, each one a cold re-prefill of the whole thing at ~440 tok/s - and ten gigabytes of pool had
    // been grown to hold that entry a second before it was thrown away.
    //
    // The file describes the data that was just loaded, so the file's list is the right one. Memory
    // contributes what the file does not carry: `pinned` and `turn_start` are not serialised, so they
    // are kept from any in-memory checkpoint at the same position.
    if (n_ckpt != (uint32_t) state.prompt.checkpoints.size()) {
        std::list<common_prompt_checkpoint> rebuilt;
        for (const auto & fc : idx.checkpoints) {
            common_prompt_checkpoint c = fc;
            for (const auto & mc : state.prompt.checkpoints) {
                if (mc.n_tokens == fc.n_tokens && mc.pos_min == fc.pos_min && mc.pos_max == fc.pos_max) {
                    c.pinned     = mc.pinned;
                    c.turn_start = mc.turn_start;
                    break;
                }
            }
            rebuilt.push_back(std::move(c));
        }
        SRV_INF(" - L2: checkpoint list on disk (%u) differs from memory (%zu) for %s; taking the file's, which describes the data just loaded\n",
                n_ckpt, state.prompt.checkpoints.size(), state.spill_path.c_str());
        state.prompt.checkpoints = std::move(rebuilt);
    }

    for (auto & c : state.prompt.checkpoints) {
        if (!l2_read_vec(f, c.data_tgt) ||
            !l2_read_vec(f, c.data_dft) ||
            !l2_read_vec(f, c.data_spec)) {
            SRV_WRN(" - L2: truncated checkpoint in %s\n", state.spill_path.c_str());
            return false;
        }
    }
    f.close();

    state.resident = true;

    const double t_ms = (ggml_time_us() - t_start) / 1000.0;
    SRV_INF(" - L2: restored %7d tokens (%.3f MiB) in %.0f ms (%.2f GB/s) from %s\n",
            state.prompt.n_tokens(), state.spill_bytes / (1024.0 * 1024.0), t_ms,
            (state.spill_bytes / 1e9) / (t_ms / 1000.0), state.spill_path.c_str());

    // [l2-fadvise] the restore just pulled the whole file through the page cache
    // and nothing will read it again soon
    l2_drop_page_cache(state.spill_path, /*flush_first*/ false);

    // [l2-copy] the file stays: the entry is now mirrored (in RAM and on disk), exactly as after a mirror.
    // Measured 2026-09-17: a 144,700-token conversation came back from disk at 22:42, the file was
    // unlinked, the conversation lived only in its slot for four minutes, the server crashed at 22:46, and
    // its next turn found an 88k-token snapshot on disk - the 60-second mirror writes cache entries, never
    // live slots. Kept, the file is what a crash falls back to; the budget reaps it when it is superseded
    // (release_superseded) or old.

    return true;
}

// [l2-spill] Remove LEGACY `l2-<pid>-<seq>.spill` scratch files left behind by
// processes that are no longer running. Those were process-local and unreadable
// by anyone else, so an orphan was pure waste. Files written by this version are
// named `l2p-...`, are meant to outlive their writer, and are never swept here.
void server_prompt_cache::sweep_orphans() const {
    if (disk_dir.empty()) {
        return;
    }

    std::error_code ec;
    for (const auto & entry : std::filesystem::directory_iterator(disk_dir, ec)) {
        if (ec) {
            break;
        }

        const std::string name = entry.path().filename().string();
        if (name.rfind("l2-", 0) != 0 || name.size() < 4 || entry.path().extension() != ".spill") {
            continue;
        }

        // l2-<pid>-<seq>.spill  (note: "l2p-" does not match the "l2-" test above)
        const size_t p0 = 3;
        const size_t p1 = name.find('-', p0);
        if (p1 == std::string::npos) {
            continue;
        }

        long long pid = 0;
        try {
            pid = std::stoll(name.substr(p0, p1 - p0));
        } catch (const std::exception &) {
            continue;
        }

        if (pid == (long long) getpid()) {
            continue;
        }

        // kill(pid, 0) succeeds only while that pid exists
        if (::kill((pid_t) pid, 0) == 0) {
            continue; // another live server owns it
        }

        SRV_WRN(" - L2: removing orphaned spill file %s\n", entry.path().c_str());
        std::filesystem::remove(entry.path(), ec);
    }
}

// [l2-persist] enforce the disk cap by dropping the least-recently-used spilled
// entries, file and all. Shared by update(), spill_all() and index_disk().
void server_prompt_cache::trim_disk() {
    if (limit_disk == 0) {
        return;
    }

    // [deep-reuse] first reap entries that have aged past reap_seconds: a spill
    // nobody has touched for that long is dead, whatever the size budget says.
    // Only fully-spilled entries (disk, no RAM copy) are reaped - a mirrored one
    // still serves the RAM tier and is left alone.
    if (reap_seconds > 0) {
        const int64_t now       = ggml_time_us();
        const int64_t threshold = reap_seconds * 1000000;
        for (auto it = states.begin(); it != states.end(); ) {
            if (it->spilled() && !it->resident && now - it->t_last_used > threshold) {
                SRV_INF(" - L2: reaping spilled entry idle for %.0f s (%d tokens)\n",
                        (now - it->t_last_used) / 1e6, it->prompt.n_tokens());
                std::remove(it->spill_path.c_str());
                it = states.erase(it);
            } else {
                ++it;
            }
        }
    }

    while (disk_size() > limit_disk) {
        auto it = lru_find(states, [](const server_prompt_cache_state & st) { return st.spilled() && !st.resident; });

        if (it == states.end()) {
            break;
        }

        SRV_WRN(" - L2: disk limit reached (%.3f / %.3f GiB), removing oldest spilled entry\n",
                disk_size() / (1024.0*1024.0*1024.0), limit_disk / (1024.0*1024.0*1024.0));

        std::remove(it->spill_path.c_str());
        states.erase(it);
    }
}

void server_prompt_cache::spill_all() {
    if (disk_dir.empty()) {
        return;
    }

    size_t n_spilled = 0;
    size_t n_bytes   = 0;

    for (auto & state : states) {
        if (state.spilled() || state.writing) {
            continue;
        }

        if (spill(state)) {
            n_spilled++;
        }
    }
    wait_writes(); // shutdown and idle sleep: the files must be on disk before the process or the model goes
    for (const auto & state : states) {
        if (state.spilled() && !state.resident) {
            n_bytes += state.spill_bytes;
        }
    }

    trim_disk();

    if (n_spilled > 0) {
        SRV_INF(" - L2: spilled %zu remaining cache entries (%.3f MiB) to %s\n",
                n_spilled, n_bytes / (1024.0 * 1024.0), disk_dir.c_str());
    }
}

void server_prompt_cache::mirror_resident() {
    if (disk_dir.empty()) {
        return;
    }

    size_t n_mirrored = 0;
    size_t n_bytes    = 0;

    poll_writes();
    for (auto & state : states) {
        if (state.spilled() || state.writing) {
            continue; // already on disk (mirrored or spilled), or on its way
        }
        if (mirror(state)) {
            n_mirrored++;
            n_bytes += state.spill_bytes;
        }
    }

    if (n_mirrored > 0) {
        SRV_INF(" - L2: mirrored %zu resident cache entries (%.3f MiB) to %s\n",
                n_mirrored, n_bytes / (1024.0 * 1024.0), disk_dir.c_str());
    }
}

void server_prompt_cache::index_disk() {
    if (disk_dir.empty()) {
        return;
    }

    const std::string prefix = std::string(L2_SPILL_PREFIX) + model_key + "-";

    struct candidate {
        std::string path;
        size_t      bytes;
        int64_t     mtime;
        int         n_tokens   = 0; // parsed from the filename
        bool        superseded = false;
    };

    std::vector<candidate> found;

    std::error_code ec;
    for (const auto & entry : std::filesystem::directory_iterator(disk_dir, ec)) {
        if (ec) {
            break;
        }

        const std::string name = entry.path().filename().string();

        // the model key is part of the name, so entries belonging to another model
        // are never even opened, let alone restored into this one
        if (name.rfind(prefix, 0) != 0 || entry.path().extension() != ".spill") {
            continue;
        }

        std::error_code ec_size;
        const auto bytes = std::filesystem::file_size(entry.path(), ec_size);
        if (ec_size) {
            continue;
        }

        const auto mtime = std::filesystem::last_write_time(entry.path(), ec_size);
        if (ec_size) {
            continue;
        }

        int n_tokens = 0;
        {
            // name is l2p-<model_key>-<n_tokens>-<hash>.spill; the count sits right
            // after the model_key and its trailing dash
            const size_t p = prefix.size();
            const size_t q = name.find('-', p);
            if (q != std::string::npos) {
                n_tokens = std::atoi(name.substr(p, q - p).c_str());
            }
        }

        found.push_back({ entry.path().string(), (size_t) bytes,
                          (int64_t) mtime.time_since_epoch().count(), n_tokens, false });
    }

    if (found.empty()) {
        return;
    }

    // [l2-superseded] a mirror writes a fresh full snapshot each time a
    // conversation grows, so the disk accumulates every intermediate depth of the
    // same conversation (measured: 300+ files, ~1 TiB, most of it superseded).
    // Age was the wrong axis to evict on - it dropped the newest snapshot of an
    // old conversation while keeping dozens of stale snapshots of the live one.
    // Mark a snapshot superseded when a strictly longer one with the same token
    // prefix exists (same conversation, later point); those go first under budget.
    //
    // Deepest first: the deepest snapshot of a conversation is never superseded,
    // and becomes a "root" that every earlier snapshot is tested against. A
    // prefix test against the deepest snapshot alone is sufficient - if an earlier
    // snapshot is a prefix of any later one, it is a prefix of the deepest one too.
    std::sort(found.begin(), found.end(),
              [](const candidate & a, const candidate & b) { return a.n_tokens > b.n_tokens; });

    std::vector<llama_tokens> roots;
    size_t n_superseded = 0;
    for (auto & c : found) {
        std::ifstream f(c.path, std::ios::binary);
        l2_spill_index_entry idx;
        if (!f || !l2_read_header(f, c.path, has_mtmd, &idx) || idx.tokens.size() == 0) {
            continue; // unreadable or empty: left where it is, not judged
        }
        f.close();

        const auto toks = idx.tokens.get_text_tokens();
        bool superseded = false;
        for (const auto & root : roots) {
            if (root.size() > toks.size() &&
                std::equal(toks.begin(), toks.end(), root.begin())) {
                superseded = true;
                break;
            }
        }
        c.superseded = superseded;
        if (superseded) {
            n_superseded++;
        } else {
            roots.push_back(toks);
        }
    }

    // keep order for the budget: every live (non-superseded) snapshot before every
    // superseded one, newest first within each. Superseded files are only kept
    // when the budget has room left after the live ones.
    std::sort(found.begin(), found.end(), [](const candidate & a, const candidate & b) {
        if (a.superseded != b.superseded) {
            return !a.superseded;
        }
        return a.mtime > b.mtime;
    });

    if (n_superseded > 0) {
        SRV_INF(" - L2: %zu superseded intermediate snapshot(s) found on disk; they are dropped first under the budget\n",
                n_superseded);
    }

    size_t budget = 0;
    size_t n_kept = 0;
    for (const auto & c : found) {
        if (limit_disk > 0 && budget + c.bytes > limit_disk) {
            SRV_WRN(" - L2: disk budget exhausted while indexing, removing %s%s\n",
                    c.path.c_str(), c.superseded ? " (superseded snapshot)" : "");
            std::remove(c.path.c_str());
            continue;
        }
        budget += c.bytes;
        found[n_kept++] = c;
    }
    found.resize(n_kept);

    // back to oldest first, so insertion order and t_last_used agree with the LRU
    std::reverse(found.begin(), found.end());

    const int64_t t_now = ggml_time_us();

    size_t n_indexed = 0;
    size_t n_bytes   = 0;
    size_t n_tokens_indexed = 0;

    for (size_t i = 0; i < found.size(); ++i) {
        const candidate & c = found[i];

        std::ifstream f(c.path, std::ios::binary);
        if (!f) {
            SRV_WRN(" - L2: cannot open %s for reading\n", c.path.c_str());
            continue;
        }

        l2_spill_index_entry idx;
        if (!l2_read_header(f, c.path, has_mtmd, &idx)) {
            // l2_read_header already said why. A file we cannot parse - an older
            // format, a truncated write - is left where it is, not deleted.
            continue;
        }
        f.close();

        if (idx.tokens.size() == 0) {
            continue;
        }

        server_prompt_cache_state state;
        state.prompt.tokens      = std::move(idx.tokens);
        state.prompt.checkpoints = std::move(idx.checkpoints);
        state.prompt.deep_reuse  = idx.deep_reuse;
        state.spill_path         = c.path;
        state.spill_bytes        = c.bytes;
        state.resident           = false; // [l2-mirror] indexed from disk: on disk, not in RAM

        // keep the relative order of the files, and keep every restored entry older
        // than anything this run creates
        state.t_last_used = t_now - (int64_t) (found.size() - i);

        n_bytes          += c.bytes;
        n_tokens_indexed += state.prompt.n_tokens();
        n_indexed++;

        states.push_back(std::move(state));
    }

    if (n_indexed > 0) {
        SRV_INF(" - L2: indexed %zu cache entries from disk (%zu tokens, %.3f MiB) in %s\n",
                n_indexed, n_tokens_indexed, n_bytes / (1024.0 * 1024.0), disk_dir.c_str());
    }
}

server_prompt_cache::~server_prompt_cache() {
    // [l2-async] let the writes in flight land, then stop the writer
    if (l2_thread.joinable()) {
        wait_writes();
        {
            std::lock_guard<std::mutex> lk(l2_mtx);
            l2_stop = true;
        }
        l2_cv.notify_all();
        l2_thread.join();
    }
    // [l2-persist] spill files deliberately survive. They are named after the model
    // and the prompt, so the next server on this disk_dir can find and reuse them.
    // Entries dropped during normal operation still unlink their file at the point
    // they are dropped - see load() and update().
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::mapped() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.mapped();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

size_t server_prompt_cache::n_tokens_resident() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (state.resident) {
            res += state.prompt.n_tokens();
        }
    }

    return res;
}

bool server_prompt_cache::contains(const server_prompt & prompt) const {
    for (auto it = states.begin(); it != states.end(); ++it) {
        // [l2-copy] a disk-only index entry does not hold the state in RAM: a save is still worth it, and
        // the snapshot it names is released once the new one is on disk
        if (!it->resident) {
            continue;
        }
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size()) {
            return true;
        }
    }

    return false;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    if (contains(prompt)) {
        SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
        return nullptr;
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt.size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size()) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            // [l2-copy] an entry with a file is not gone for good yet: the longer snapshot that supersedes
            // it reaches disk at the next mirror (or an eviction), and until then this file is the only
            // copy of the conversation a crash leaves. It stays as a disk-only index entry; spill() of the
            // longer one releases it (release_superseded)
            if (it->spilled()) {
                it->data.main.clear(); it->data.main.shrink_to_fit();
                it->data.drft.clear(); it->data.drft.shrink_to_fit();
                for (auto & c : it->prompt.checkpoints) {
                    c.data_tgt.clear();  c.data_tgt.shrink_to_fit();
                    c.data_dft.clear();  c.data_dft.shrink_to_fit();
                    c.data_spec.clear(); c.data_spec.shrink_to_fit();
                }
                it->prompt.checkpoints.clear();
                it->resident = false;
                ++it;
                continue;
            }

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            // [cache-ladder] Rung one: shed fidelity before evicting anything.
            //
            // The victim is scored (deep_reuse, t_last_used, degrade_level), lowest
            // first: a conversation that has never rolled back sheds its deep
            // checkpoints before one that has (they are dead weight in a pure
            // append-only history), and the oldest goes before the newest, so the
            // busy conversation keeps its granularity. degrade_level spreads the
            // loss within a class so one entry is not stripped while its equal
            // keeps everything.
            {
                std::list<server_prompt_cache_state>::iterator best = states.end();
                for (auto it = states.begin(); it != states.end(); ++it) {
                    if (!it->can_degrade()) {
                        continue;
                    }
                    const bool better =
                        best == states.end() ||
                        (int) it->prompt.deep_reuse <  (int) best->prompt.deep_reuse ||
                        (it->prompt.deep_reuse == best->prompt.deep_reuse && it->t_last_used <  best->t_last_used) ||
                        (it->prompt.deep_reuse == best->prompt.deep_reuse && it->t_last_used == best->t_last_used && it->degrade_level < best->degrade_level);
                    if (better) {
                        best = it;
                    }
                }
                // a rung that frees nothing still charges the level, so the next pass picks the next entry;
                // falling through here removed a full entry while its neighbours had every rung left
                if (best != states.end()) {
                    const int level = best->degrade_level;
                    if (degrade(*best) || best->degrade_level != level) {
                        continue;
                    }
                }
            }

            // [l2-spill] prefer moving the oldest resident entry to disk over
            // destroying it. Spilled entries keep their index in RAM but stop
            // counting toward the size limit.
            auto it = lru_find_inactive_first(states, active_seconds);

            if (it == states.end()) {
                break; // nothing resident left to free
            }

            if (spill(*it)) {
                continue;
            }

            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    it->size() / (1024.0 * 1024.0));

            states.erase(it);
        }
    }

    server_state_buf state_data_tgt;
    server_state_buf state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.deep_reuse  =*/ prompt.deep_reuse,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
        /*.spill_path  =*/ {},   // [l2-spill] resident on creation
        /*.spill_bytes =*/ 0,
        /*.resident    =*/ true,
        /*.t_last_used =*/ ggml_time_us(),
    });

    return &states.back();
}

size_t server_prompt_cache::n_tokens_largest_resident() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (state.resident) {
            res = std::max(res, state.prompt.tokens.size());
        }
    }

    return res;
}

// the entry that beats the slot's own prompt on BOTH f_keep and f_sim, or end(); the two figures come back
// so load() can log the choice it is about to act on
std::list<server_prompt_cache_state>::iterator server_prompt_cache::find_it(const server_prompt & prompt, const server_tokens & tokens_new, float & f_keep_best, float & f_sim_best) {
    const int lcp_best = prompt.tokens.get_common_prefix(tokens_new);

    f_keep_best = prompt.tokens.size() > 0 ? float(lcp_best) / prompt.tokens.size() : -1.0f; // empty slot: any cache entry wins
    f_sim_best  = float(lcp_best) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.end();

    // the closest entry by common prefix, thresholds aside: named in the log when a long prompt misses, so a
    // re-prefill can be read for its cause (a head that changed, a prefix that is only a fraction of the entry,
    // an entry that is not there) instead of guessed. Measured 2026-09-18: five re-prefills over 100k tokens in
    // one evening and only one of them explained by a line in the log.
    size_t n_closest = 0;
    int    lcp_closest = -1;

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        if (lcp_cur > lcp_closest) {
            lcp_closest = lcp_cur;
            n_closest   = it->prompt.tokens.size();
        }

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        // more of the new prompt reused (f_sim) at no worse a keep fraction is a better entry. the
        // keep comparison must admit EQUALITY: every entry that is a pure prefix of the conversation
        // has f_keep = 1.0, and with a strict test the first such entry the list happened to hold
        // won for good - measured: an 83,701-token state restored while a 112,122-token one sat in
        // the cache, and 28k tokens were prefilled again
        if (f_keep_best <= f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;

            it_best = it;
        }
    }

    // a prompt served from its own seat is not a miss: the seat's prefix is at least as long as any entry's
    if (it_best == states.end() && tokens_new.size() >= 4096 && lcp_best < lcp_closest) {
        if (lcp_closest < 0) {
            SRV_INF("prompt cache: no entry for a %zu-token prompt (%zu entries, none shares a prefix)\n",
                    tokens_new.size(), states.size());
        } else {
            const float f_keep_c = n_closest > 0 ? float(lcp_closest) / n_closest : 0.0f;
            SRV_INF("prompt cache: no entry taken for a %zu-token prompt: closest of %zu entries has %zu tokens, lcp %d (f_keep %.3f, f_sim %.3f)%s\n",
                    tokens_new.size(), states.size(), n_closest, lcp_closest, f_keep_c, float(lcp_closest) / tokens_new.size(),
                    f_keep_c < 0.25f ? " - below the 0.25 f_keep floor" : "");
        }
    }

    return it_best;
}

const server_prompt_cache_state * server_prompt_cache::find(const server_prompt & prompt, const server_tokens & tokens_new) {
    float f_keep = 0.0f;
    float f_sim  = 0.0f;

    const auto it = find_it(prompt, tokens_new, f_keep, f_sim);

    return it == states.end() ? nullptr : &*it;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    float f_keep_best = 0.0f;
    float f_sim_best  = 0.0f;

    auto it_best = find_it(prompt, tokens_new, f_keep_best, f_sim_best);

    if (it_best != states.end()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

        it_best->t_last_used = ggml_time_us(); // [l2-spill] LRU bookkeeping

        // [l2-spill] the winning entry may have its bulk on disk
        if (it_best->spilled() && !unspill(*it_best)) {
            SRV_WRN("%s", " - L2: failed to read spilled entry back, discarding it\n");

            std::remove(it_best->spill_path.c_str());
            states.erase(it_best);

            return true; // nothing restored, but the slot is untouched
        }

        {
            auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }

            data.clear();
            data.shrink_to_fit();
        }

        {
            auto & data = it_best->data.drft;

            const bool has_drft = !data.empty();

            // an entry written by a server that ran a draft context carries the draft's KV; a server
            // without one (a different --spec-type, or none) restores the target and drops the draft
            // state - the draft is an optimisation and its cache a copy of the target's, never the
            // conversation. the disk tier outlives the configuration that wrote it, so this happens
            if (has_drft && !ctx_dft) {
                SRV_WRN("cached entry carries %zu bytes of draft state and this server has no draft context - dropping the draft state\n", data.size());

                data.clear();
                data.shrink_to_fit();
            }

            if (!data.empty()) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }

                data.clear();
                data.shrink_to_fit();
            }

            // [draft-state] the entry brings no draft state (the ladder's rung 3 dropped it) while the
            // seat's draft KV may still hold the previous conversation - or a SHORTER snapshot of this one,
            // which begin() has no reason to cut. Under the restored target those cells sit at the wrong
            // positions and every speculative batch fails llama_batch_allocr's check (measured 2026-10-08
            // on GLM: target restored to 3511 tokens, draft at 3488, "inconsistent sequence positions" on
            // every step, speculation off for the request). Drop them: an empty draft sequence skips the
            // check and tracks the target again from the next batch - what the speculative layer does for
            // a skipped media span. Only acceptance suffers, until the draft has re-seen enough context
            if (!has_drft && ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
                SRV_INF(" - the entry carries no draft state: dropped the seat's draft KV for sequence %d\n", id_slot);
            }
        }

        if (it_best->spilled()) {
            // [l2-copy] the state moved into the slot; the file keeps standing for the conversation until a
            // longer snapshot of it is on disk. The entry stays as an index of that file: tokens for the
            // prefix match, no RAM
            server_prompt stub;
            stub.tokens = it_best->prompt.tokens.clone();

            prompt = std::move(it_best->prompt);

            it_best->prompt   = std::move(stub);
            it_best->resident = false;
            it_best->t_last_used = ggml_time_us();
        } else {
            prompt = std::move(it_best->prompt);

            states.erase(it_best);
        }
    }

    return true;
}

void server_prompt_cache::update() {
    poll_writes();

    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size + pending_release_bytes()) {
            // [l2-spill] move the oldest resident entry to disk rather than
            // destroying it. Spilled entries stay in `states` (their token list
            // is the index) but no longer count toward the RAM limit.
            auto it = lru_find_inactive_first(states, active_seconds);

            if (it == states.end()) {
                break; // everything resident has already been spilled
            }

            if (spill(*it)) {
                continue;
            }

            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", it->size() / (1024.0 * 1024.0));

            states.erase(it);
        }
    }

    // [l2-spill] enforce the disk cap: drop the oldest spilled entries. Done
    // after the spill pass above so a fresh spill can push out an older one.
    trim_disk();

    // average size per token -- must count spilled bytes too, otherwise this
    // collapses once entries move to disk and limit_tokens stops binding
    size_t bytes_total = 0;
    for (const auto & state : states) {
        bytes_total += state.size_total();
    }

    const float size_per_token = std::max<float>(1.0f, float(bytes_total) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    // limit_size == 0 here means "no memory limit": --cache-ram 0 disables the
    // cache before it is ever constructed (server-context.cpp), so the only way
    // to reach this with 0 is --cache-ram -1. Treating that as "no budget to
    // grow into" left the token limit at its base value, which made -1 ("no
    // limit") evict MORE aggressively than any large finite value.
    const size_t limit_tokens_cur = limit_size > 0
        ? std::max<size_t>(limit_tokens, limit_size/size_per_token)
        : std::numeric_limits<size_t>::max();

    // [l2-spill] The token limit is the RAM tier's: it is derived from limit_size (the bytes the RESIDENT
    // entries may hold) and exists so a misjudged size_per_token cannot let them outgrow it. The disk
    // tier has its own budget, limit_disk in bytes, enforced by trim_disk() above - so spilled entries
    // must not be counted here, or the RAM budget bounds the disk tier as well. Measured 2026-09-07 on
    // GLM-5.3-Flash: 80 GiB of --cache-ram and 256 GiB of --cache-disk, and still
    //   cache token limit (327680, est: 1676406) reached, removing least-recently-used entry
    // five times in one run, destroying spilled entries the disk had room for, because n_tokens() summed
    // both tiers. And an entry the RAM tier cannot keep goes to disk, as everywhere else in this cache;
    // it is destroyed only when it cannot be spilled.
    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens_resident() > limit_tokens_cur + pending_release_tokens()) {
            auto it = lru_find_inactive_first(states, active_seconds);
            if (it == states.end()) {
                break;
            }

            SRV_WRN(" - cache token limit (%zu, est: %zu) reached for the resident tier (%zu tokens), %s least-recently-used entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, n_tokens_resident(), disk_dir.empty() ? "removing" : "spilling", it->size_total() / (1024.0 * 1024.0));

            if (spill(*it)) {
                continue;
            }

            states.erase(it);
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

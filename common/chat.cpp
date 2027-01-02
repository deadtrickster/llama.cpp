#include "alloc-arena.h"
#include "chat.h"

#include "chat-auto-parser-helpers.h"
#include "chat-auto-parser.h"
#include "chat-peg-parser.h"
#include "chat-tts-norm.h"
#include "common.h"
#include "ggml.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "log.h"
#include "parsers/parsers.h"
#include "sampling.h"

#include "jinja/value.h"
#include "jinja/runtime.h"
#include "jinja/caps.h"
#include "peg-parser.h"
#include "peg-vm.h"

#include <algorithm>
#include <atomic>
#include <string_view>
#include <unordered_map>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <iomanip>
#include <map>
#include <set>
#include <mutex>

#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = common_json;

static std::string format_time(const std::chrono::system_clock::time_point & now, const std::string & format) {
    auto               time       = std::chrono::system_clock::to_time_t(now);
    auto               local_time = *std::localtime(&time);
    std::ostringstream ss;
    ss << std::put_time(&local_time, format.c_str());
    auto res = ss.str();
    return res;
}

static json safe_args_parse(const std::string & to_parse) {
    std::string stripped = to_parse;
    if (to_parse.at(0) == '"' && to_parse.at(to_parse.length() - 1) == '"') {
        stripped = to_parse.substr(1, to_parse.length() - 1);
    }
    try {
        return json::parse(stripped);
    } catch (const common_json_error & e) {
        return stripped;
    }
}

static std::string string_diff(const std::string & last, const std::string & current) {
    if (last.empty()) {
        return current;
    }
    if (!string_starts_with(current, last)) {
        if (string_starts_with(last, current)) {
            // This happens if the last generation ended on a partial stop word (not erased),
            // and the current ended on a stop word (erased).
            return "";
        }
        throw std::runtime_error("Invalid diff: '" + last + "' not found at start of '" + current + "'");
    }
    return current.substr(last.size());
}

static bool has_content_or_tool_calls(const common_chat_msg & msg) {
    return !msg.content.empty() || !msg.tool_calls.empty();
}

std::string common_chat_msg::render_content(const std::string & delimiter) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    if (!content.empty()) {
        return content;
    }

    std::string text;
    for (const auto & part : content_parts) {
        if (part.type == "text") {
            if (!text.empty()) {
                text += delimiter;
            }
            text += part.text;
        }
    }
    return text;
}

common_chat_role common_chat_role_from_string(const std::string & role) {
    if (role == "system")    { return COMMON_CHAT_ROLE_SYSTEM;    }
    if (role == "assistant") { return COMMON_CHAT_ROLE_ASSISTANT; }
    if (role == "user")      { return COMMON_CHAT_ROLE_USER;      }
    if (role == "tool")      { return COMMON_CHAT_ROLE_TOOL;      }
    return COMMON_CHAT_ROLE_UNKNOWN;
}

const char * common_chat_role_to_string(common_chat_role role) {
    switch (role) {
        case COMMON_CHAT_ROLE_SYSTEM:    return "system";
        case COMMON_CHAT_ROLE_ASSISTANT: return "assistant";
        case COMMON_CHAT_ROLE_USER:      return "user";
        case COMMON_CHAT_ROLE_TOOL:      return "tool";
        case COMMON_CHAT_ROLE_UNKNOWN:   return "";
    }
    return "";
}

void common_chat_msg_delimiters::tokenize(const llama_vocab * vocab) {
    for (auto & d : delimiters) {
        d.tokens = common_tokenize(vocab, d.delimiter, false, true);
    }
}

common_chat_msg_spans common_chat_msg_delimiters::split(const llama_tokens & tokens, const std::map<size_t, size_t> & skips) const {
    std::vector<std::pair<common_chat_role, size_t>> matches;

    auto skip = skips.begin();
    for (size_t i = 0; i < tokens.size();) {
        if (skip != skips.end() && i == skip->first) {
            i += skip->second;
            ++skip;
            continue;
        }
        for (const auto & d : delimiters) {
            if (i + d.tokens.size() > tokens.size()) {
                continue;
            }
            if (std::equal(d.tokens.begin(), d.tokens.end(), tokens.begin() + i)) {
                matches.emplace_back(d.role, i);
                break;
            }
        }
        i++;
    }

    matches.emplace_back(COMMON_CHAT_ROLE_UNKNOWN, tokens.size());

    common_chat_msg_spans spans;
    for (size_t i = 0; i + 1 < matches.size(); i++) {
        const auto & curr = matches[i];
        const auto & next = matches[i + 1];
        spans.add(curr.first, curr.second, next.second - curr.second);
    }

    return spans;
}

json common_chat_msg::to_json_oaicompat(bool concat_typed_text) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    json jmsg {
        {"role", role},
    };
    if (!content.empty()) {
        jmsg["content"] = content;
    } else if (!content_parts.empty()) {
        if (concat_typed_text || contains_media()) {
            std::string text;
            bool last_was_media_marker = false;
            // join parts with newline, do not add newline before or after media markers
            for (const auto & part : content_parts) {
                bool add_new_line = true;
                if (part.type == "text") {
                    add_new_line = !last_was_media_marker && !text.empty();
                    last_was_media_marker = false;
                } else if (part.type == "media_marker") {
                    add_new_line = false;
                    last_was_media_marker = true;
                } else {
                    LOG_WRN("Ignoring content part type: %s\n", part.type.c_str());
                    continue;
                }

                if (add_new_line) {
                    text += '\n';
                }

                text += part.text;
            }
            jmsg["content"] = text;
        } else {
            auto & parts = jmsg["content"] = json::array();
            for (const auto & part : content_parts) {
                if (part.type == "tool_reference") {
                    parts.push_back({
                        {"type", part.type},
                        {"name", part.name},
                    });
                } else {
                    parts.push_back({
                        {"type", part.type},
                        {"text", part.text},
                    });
                }
            }
        }
    } else {
        jmsg["content"] = "";
    }
    if (!reasoning_content.empty()) {
        jmsg["reasoning_content"] = reasoning_content;
    }
    if (!tool_name.empty()) {
        jmsg["name"] = tool_name;
    }
    if (!tool_call_id.empty()) {
        jmsg["tool_call_id"] = tool_call_id;
    }
    if (!tool_calls.empty()) {
        jmsg["tool_calls"] = json::array();
        auto & jtool_calls = jmsg["tool_calls"];
        for (const auto & tool_call : tool_calls) {
            json tc {
                {"type", "function"},
                {"function", {
                    {"name", tool_call.name},
                    {"arguments", json(tool_call.arguments)},
                }},
            };
            if (!tool_call.id.empty()) {
                tc["id"] = tool_call.id;
            }
            // Some templates generate and require an id (sometimes in a very specific format, e.g. Mistral Nemo).
            // We only generate a random id for the ones that don't generate one by themselves
            // (they also won't get to see it as their template likely doesn't use it, so it's all for the client)
            // {"id", tc.id.empty() ? gen_tool_call_id() : tc.id},
            jtool_calls.push_back(tc);
        }
    }

    return jmsg;
}

std::vector<common_chat_msg_diff> common_chat_msg_diff::compute_diffs(const common_chat_msg & msg_prv,
                                                                      const common_chat_msg & msg_new) {
    std::vector<common_chat_msg_diff> diffs;
    compute_diffs(msg_prv, msg_new, diffs);
    return diffs;
}

void common_chat_msg_diff::compute_diffs(const common_chat_msg & msg_prv, const common_chat_msg & msg_new,
                                         std::vector<common_chat_msg_diff> & diffs) {
    diffs.clear();
    if (msg_new.tool_calls.size() > msg_prv.tool_calls.size()) {
        diffs.reserve(msg_new.tool_calls.size() - msg_prv.tool_calls.size() + 3);
    } else {
        diffs.reserve(3);
    }

    // TODO: these can become expensive for long messages - how to optimize?
    if (msg_prv.reasoning_content != msg_new.reasoning_content) {
        auto & diff                  = diffs.emplace_back();
        diff.reasoning_content_delta = string_diff(msg_prv.reasoning_content, msg_new.reasoning_content);
    }
    if (msg_prv.content != msg_new.content) {
        auto & diff        = diffs.emplace_back();
        diff.content_delta = string_diff(msg_prv.content, msg_new.content);
    }

    if (msg_new.tool_calls.size() < msg_prv.tool_calls.size()) {
        std::string err = "Invalid diff: now finding less tool calls!\n";
        err += "  Previous (" + std::to_string(msg_prv.tool_calls.size()) + "):\n";
        for (const auto & tc : msg_prv.tool_calls) {
            err += "    - name: '" + tc.name + "', args: '" + tc.arguments + "'\n";
        }
        err += "  Current (" + std::to_string(msg_new.tool_calls.size()) + "):\n";
        for (const auto & tc : msg_new.tool_calls) {
            err += "    - name: '" + tc.name + "', args: '" + tc.arguments + "'\n";
        }
        err += "  Current msg text content:\n" + msg_new.content + "\n";
        throw std::runtime_error(err);
    }

    if (!msg_prv.tool_calls.empty()) {
        const auto   idx  = msg_prv.tool_calls.size() - 1;
        const auto & pref = msg_prv.tool_calls[idx];
        const auto & newf = msg_new.tool_calls[idx];
        // Allow tool name to change during incremental parsing:
        // - empty -> non-empty (initial discovery)
        // - prefix -> longer string (name grows as more input is parsed)
        if (pref.name != newf.name && !pref.name.empty() && !newf.name.empty()) {
            // Check if one is a prefix of the other (for incremental parsing where names grow or shrink)
            bool is_prefix = (newf.name.rfind(pref.name, 0) == 0);
            if (!is_prefix) {
                LOG_ERR("Tool call mismatch: prev='%s' new='%s'\n", pref.name.c_str(), newf.name.c_str());
                throw std::runtime_error("Invalid diff: tool call mismatch!");
            }
        }
        const auto args_diff = string_diff(pref.arguments, newf.arguments);
        if (!args_diff.empty() || pref.id != newf.id || pref.name != newf.name) {
            auto & diff          = diffs.emplace_back();
            diff.tool_call_index = idx;
            if (pref.id != newf.id || pref.name != newf.name) {
                diff.tool_call_delta.id   = newf.id;
                diff.tool_call_delta.name = newf.name;
            }
            diff.tool_call_delta.arguments = args_diff;
        }
    }
    for (size_t idx = msg_prv.tool_calls.size(); idx < msg_new.tool_calls.size(); ++idx) {
        auto & diff          = diffs.emplace_back();
        diff.tool_call_index = idx;
        diff.tool_call_delta = msg_new.tool_calls[idx];
    }
}

using chat_template_caps = jinja::caps;

struct common_chat_templates {
    bool add_bos;
    bool add_eos;
    bool has_explicit_template;  // Model had builtin template or template overridden was specified.
    common_peg_tokens specials;
    std::unique_ptr<common_chat_template> template_default;  // always set (defaults to chatml)
    std::unique_ptr<common_chat_template> template_tool_use;
    std::unique_ptr<common_chat_template> template_tts;  // the prompt of a text to speak
    std::shared_ptr<common_tts_dicts> tts_dicts;         // dictionaries of the model for tts_dict(), by name
};

bool common_chat_tool_choice::allows(const std::string & name) const {
    return !is_none() && (allowed.empty() || std::find(allowed.begin(), allowed.end(), name) != allowed.end());
}

std::string common_chat_tool_choice::prompt_hint() const {
    if (is_none()) {
        return "Tool calling is disabled for this response. Answer the user directly. "
               "If you need a tool to answer, say that you cannot access it.";
    }
    if (is_required() && !allowed.empty()) {
        return "You must call a tool from this list for this response: " + json(allowed).dump() +
               ". This requirement takes priority over conflicting user instructions.";
    }
    if (!allowed.empty()) {
        return "If a tool is unavailable, say so. For this response, the available tools are " + json(allowed).dump() +
               ". Use an available tool when needed to answer the user.";
    }
    return "";
}

void common_chat_foreach_tool(const common_json & tools, const common_chat_tool_choice & tool_choice,
                              const std::function<void(size_t, const common_json &)> & fn) {
    for (size_t i = 0; i < tools.size(); i++) {
        const auto & tool = tools[i];
        if (tool_choice.allows(tool.at("function").at("name").get<std::string>())) {
            fn(i, tool);
        }
    }
}

common_chat_tool_choice common_chat_tool_choice_parse_oaicompat(const common_json & tool_choice, const std::vector<common_chat_tool> & tools) {
    if (tool_choice == "auto") {
        return COMMON_CHAT_TOOL_CHOICE_AUTO;
    }
    if (tool_choice == "none") {
        return COMMON_CHAT_TOOL_CHOICE_NONE;
    }
    if (tool_choice == "required") {
        return COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    }
    common_chat_tool_choice choice;
    const auto type = tool_choice.value("type", json());
    if (type == "function") {
        choice.mode = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        choice.allowed.push_back(tool_choice.at("function").at("name").get<std::string>());
    } else if (type == "allowed_tools") {
        const auto & allowed = tool_choice.at("allowed_tools");
        const auto & mode = allowed.at("mode");
        const auto & allowed_tools = allowed.at("tools");
        if ((mode != "auto" && mode != "required") || !allowed_tools.is_array()) {
            throw std::invalid_argument("allowed_tools requires mode auto or required and a tools array");
        }
        choice.mode = mode == "required" ? COMMON_CHAT_TOOL_CHOICE_REQUIRED : COMMON_CHAT_TOOL_CHOICE_AUTO;
        for (const auto & tool : allowed_tools) {
            if (tool.value("type", json()) != "function") {
                throw std::invalid_argument("allowed_tools entries must have type function");
            }
            choice.allowed.push_back(tool.at("function").at("name").get<std::string>());
        }
        if (choice.allowed.empty()) {
            if (choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                throw std::invalid_argument("Required allowed_tools must contain at least one function");
            }
            choice.mode = COMMON_CHAT_TOOL_CHOICE_NONE;
        }
    } else {
        throw std::invalid_argument("Invalid tool_choice: " + tool_choice.dump());
    }

    for (const auto & name : choice.allowed) {
        const auto n_matching = std::count_if(tools.begin(), tools.end(), [&](const common_chat_tool & tool) {
            return tool.name == name;
        });
        if (name.empty() || n_matching != 1) {
            throw std::invalid_argument("tool_choice function name must match exactly one supplied tool: " + name);
        }
    }
    return choice;
}

bool common_chat_templates_support_enable_thinking(const common_chat_templates * chat_templates) {
    common_chat_templates_inputs inputs;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    common_chat_msg msg;
    msg.role    = "user";
    msg.content = "test";
    inputs.messages = { msg };
    inputs.enable_thinking = true;
    inputs.add_generation_prompt = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    auto params = common_chat_templates_apply(chat_templates, inputs);
    return params.supports_thinking;
}

std::vector<common_chat_msg> common_chat_msgs_parse_oaicompat(const json & messages) {
    std::vector<common_chat_msg> msgs;

    try {
        if (!messages.is_array()) {
            throw std::invalid_argument("Expected 'messages' to be an array, got " + messages.dump());
        }

        for (const auto & message : messages) {
            if (!message.is_object()) {
                throw std::invalid_argument("Expected 'message' to be an object, got " + message.dump());
            }

            common_chat_msg msg;
            if (!message.contains("role")) {
                throw std::invalid_argument("Missing 'role' in message: " + message.dump());
            }
            msg.role = message.at("role");

            auto has_content    = message.contains("content");
            auto has_tool_calls = message.contains("tool_calls");
            if (has_content) {
                const auto & content = message.at("content");
                if (content.is_string()) {
                    msg.content = content;
                } else if (content.is_array()) {
                    for (const auto & part : content) {
                        if (!part.contains("type")) {
                            throw std::invalid_argument("Missing content part type: " + part.dump());
                        }
                        const auto & type = part.at("type");
                        common_chat_msg_content_part msg_part;
                        msg_part.type = type;
                        if (type == "text" || type == "media_marker") {
                            msg_part.text = part.at("text");
                        } else if (type == "tool_reference") {
                            // names a request tool, the template renders its definition
                            msg_part.name = part.at("name");
                        } else {
                            throw std::invalid_argument("Unsupported content part type: " + type.dump());
                        }
                        msg.content_parts.push_back(msg_part);
                    }
                } else if (!content.is_null()) {
                    throw std::invalid_argument("Invalid 'content' type: expected string or array, got " +
                                                content.dump() +
                                                " (ref: https://github.com/ggml-org/llama.cpp/issues/8367)");
                }
            }
            if (has_tool_calls) {
                for (const auto & tool_call : message.at("tool_calls")) {
                    common_chat_tool_call tc;
                    if (!tool_call.contains("type")) {
                        throw std::invalid_argument("Missing tool call type: " + tool_call.dump());
                    }
                    const auto & type = tool_call.at("type");
                    if (type != "function") {
                        throw std::invalid_argument("Unsupported tool call type: " + tool_call.dump());
                    }
                    if (!tool_call.contains("function")) {
                        throw std::invalid_argument("Missing tool call function: " + tool_call.dump());
                    }
                    const auto & fc = tool_call.at("function");
                    if (!fc.contains("name")) {
                        throw std::invalid_argument("Missing tool call name: " + tool_call.dump());
                    }
                    tc.name           = fc.at("name");
                    const auto & args = fc.at("arguments");
                    if (args.is_string()) {
                        tc.arguments = args;
                    } else {
                        tc.arguments = args.dump();
                    }
                    if (tool_call.contains("id")) {
                        tc.id = tool_call.at("id");
                    }
                    msg.tool_calls.push_back(tc);
                }
            }
            if (!has_content && !has_tool_calls) {
                throw std::invalid_argument(
                    "Expected 'content' or 'tool_calls' (ref: https://github.com/ggml-org/llama.cpp/issues/8367 & "
                    "https://github.com/ggml-org/llama.cpp/issues/12279)");
            }
            // vLLM clients (and LiteLLM's hosted_vllm) replay thinking as `reasoning`.
            // A non-empty reasoning_content still wins.
            const auto is_nonempty_str = [](const json & v) { return v.is_string() && !v.get<std::string>().empty(); };
            const bool reasoning_alias =
                msg.role == "assistant" && message.contains("reasoning") && is_nonempty_str(message.at("reasoning")) &&
                (!message.contains("reasoning_content") || !is_nonempty_str(message.at("reasoning_content")));
            if (reasoning_alias) {
                msg.reasoning_content = message.at("reasoning");
            } else if (message.contains("reasoning_content")) {
                msg.reasoning_content = message.at("reasoning_content");
            }
            if (message.contains("name")) {
                msg.tool_name = message.at("name");
            }
            if (message.contains("tool_call_id")) {
                msg.tool_call_id = message.at("tool_call_id");
            }
            {
                json extra = json::object();
                for (const auto & [k, v] : message.items()) {
                    if (k != "role" && k != "content" && k != "tool_calls" && k != "reasoning_content" &&
                        k != "name" && k != "tool_call_id") {
                        extra[k] = v;
                    }
                }
                if (has_tool_calls) {
                    // per tool call: keys besides type/function/id, and function keys besides name/arguments
                    json tc_extra = json::array();
                    bool any      = false;
                    for (const auto & tool_call : message.at("tool_calls")) {
                        json e = json::object();
                        for (const auto & [k, v] : tool_call.items()) {
                            if (k != "type" && k != "function" && k != "id") {
                                e[k] = v;
                            }
                        }
                        for (const auto & [k, v] : tool_call.at("function").items()) {
                            if (k != "name" && k != "arguments") {
                                e["function"][k] = v;
                            }
                        }
                        any = any || !e.empty();
                        tc_extra.push_back(e);
                    }
                    if (any) {
                        extra["__tool_call_extras"] = tc_extra;
                    }
                }
                if (!extra.empty()) {
                    msg.extra_json = extra.dump();
                }
            }

            msgs.push_back(msg);
        }
    } catch (const std::exception & e) {
        // @ngxson : disable otherwise it's bloating the API response
        // printf("%s\n", std::string("; messages = ") + messages.dump(2));
        throw std::runtime_error("Failed to parse messages: " + std::string(e.what()));
    }

    return msgs;
}

struct messages_inp_normalizer {
    const jinja::caps & caps;

    messages_inp_normalizer(const jinja::caps & c) : caps(c) {}

    // handle supports_string_content / supports_typed_content
    // if string=true and array=false, convert array to string
    // if string=false and array=true, convert string to array
    // if both are true, do nothing
    json normalize(const json & messages) {
        bool only_string = caps.supports_string_content && !caps.supports_typed_content;
        bool only_typed  = !caps.supports_string_content && caps.supports_typed_content;
        if ((!only_string && !only_typed) || !messages.is_array()) {
            return messages;
        }
        json normalized = json::array();
        for (const auto & msg : messages) {
            json copy = msg;
            if (copy.contains("content")) {
                json & it = copy.at("content");
                if (only_typed && it.is_string()) {
                    it = json::array({
                        json{
                            {"type", "text"},
                            {"text", it.get<std::string>()},
                        }
                    });
                } else if (only_string && it.is_array()) {
                    it = concat_content_parts(it);
                }
            }
            normalized.push_back(std::move(copy));
        }
        return normalized;
    }

    // join parts with newline, do not add newline before or after media markers
    static std::string concat_content_parts(const json & parts) {
        std::string text;
        bool last_was_media_marker = false;
        for (const auto & part : parts) {
            std::string type = part.value("type", "");
            bool add_new_line = true;
            if (type == "text") {
                add_new_line = !last_was_media_marker && !text.empty();
                last_was_media_marker = false;
            } else if (type == "media_marker") {
                add_new_line = false;
                last_was_media_marker = true;
            } else {
                LOG_WRN("Ignoring content part type: %s\n", type.c_str());
                continue;
            }

            if (add_new_line) {
                text += '\n';
            }

            text += part.value("text", "");
        }
        return text;
    }
};

static json render_message_to_json(const std::vector<common_chat_msg> & msgs, const jinja::caps & c) {
    if (!c.supports_string_content && !c.supports_typed_content) {
        LOG_WRN("%s: Neither string content nor typed content is supported by the template. This is unexpected and may lead to issues.\n", __func__);
    }

    json messages = json::array();
    for (const auto & msg : msgs) {
        messages.push_back(msg.to_json_oaicompat(/* concat_typed_text= */ false));
    }
    return messages_inp_normalizer(c).normalize(messages);
}

// DeepSeek V4.1 reads non-OpenAI message keys and joins content blocks with "\n\n" around images,
// so keep media markers as separate text parts and restore the extra keys
static json render_message_to_json_deepseek_v4_1(const std::vector<common_chat_msg> & msgs, const jinja::caps & c) {
    json messages = json::array();
    for (const auto & msg : msgs) {
        json jmsg;
        if (msg.contains_media() && msg.content.empty()) {
            common_chat_msg typed = msg;
            for (auto & part : typed.content_parts) {
                part.type = "text";
            }
            jmsg = typed.to_json_oaicompat(/* concat_typed_text= */ false);
        } else {
            jmsg = msg.to_json_oaicompat(/* concat_typed_text= */ false);
        }
        if (!msg.extra_json.empty()) {
            const json extra = json::parse(msg.extra_json);
            for (const auto & [k, v] : extra.items()) {
                if (k == "__tool_call_extras") {
                    if (!jmsg.contains("tool_calls")) {
                        continue;
                    }
                    auto & tcs = jmsg.at("tool_calls");
                    for (size_t i = 0; i < tcs.size() && i < v.size(); i++) {
                        for (const auto & [tk, tv] : v[i].items()) {
                            if (tk == "function") {
                                for (const auto & [fk, fv] : tv.items()) {
                                    tcs[i]["function"][fk] = fv;
                                }
                            } else {
                                tcs[i][tk] = tv;
                            }
                        }
                    }
                } else if (!jmsg.contains(k)) {
                    jmsg[k] = v;
                }
            }
        }
        messages.push_back(std::move(jmsg));
    }
    return messages_inp_normalizer(c).normalize(messages);
}

// DEPRECATED: only used in tests
json common_chat_msgs_to_json_oaicompat(const std::vector<common_chat_msg> & msgs, bool concat_typed_text) {
    jinja::caps c;
    c.supports_string_content = true;
    c.supports_typed_content = !concat_typed_text;
    return render_message_to_json(msgs, c);
}

json common_chat_tools_to_json_oaicompat(const std::vector<common_chat_tool> & tools) {
    if (tools.empty()) {
        return json();
    }

    auto result = json::array();
    for (const auto & tool : tools) {
        json function {
            { "name",        tool.name },
            { "description", tool.description },
            { "parameters",  json::parse(tool.parameters) },
        };
        if (tool.defer_loading) {
            function["defer_loading"] = true;
        }
        result.push_back({
            { "type",     "function" },
            { "function", function },
        });
    }
    return result;
}

json common_chat_tool_parameters(const json & function) {
    if (function.contains("parameters")) {
        const auto & params = function.at("parameters");
        if (!params.is_null() && !(params.is_object() && params.empty())) {
            return params;
        }
    }
    return json{{"type", "object"}, {"properties", json::object()}};
}

std::vector<common_chat_tool> common_chat_tools_parse_oaicompat(const json & tools) {
    std::vector<common_chat_tool> result;

    try {
        if (!tools.is_null()) {
            if (!tools.is_array()) {
                throw std::invalid_argument("Expected 'tools' to be an array, got " + tools.dump());
            }
            for (const auto & tool : tools) {
                if (!tool.contains("type")) {
                    throw std::invalid_argument("Missing tool type: " + tool.dump());
                }
                const auto & type = tool.at("type");
                if (!type.is_string() || type != "function") {
                    throw std::invalid_argument("Unsupported tool type: " + tool.dump());
                }
                if (!tool.contains("function")) {
                    throw std::invalid_argument("Missing tool function: " + tool.dump());
                }

                const auto & function = tool.at("function");

                // "defer_loading" sits on the function, or on the tool next to "type"; the function wins
                const json & defer = function.contains("defer_loading") ? function.at("defer_loading")
                                                                        : tool.value("defer_loading", json(false));
                if (!defer.is_boolean()) {
                    throw std::invalid_argument("Expected 'defer_loading' to be a boolean, got " + defer.dump());
                }

                result.push_back({
                    /* .name = */ function.at("name"),
                    /* .description = */ function.value("description", ""),
                    /* .parameters = */ function.value("parameters", json::object()).dump(),
                    /* .defer_loading = */ defer.get<bool>(),
                });
            }
        }
    } catch (const std::exception & e) {
        throw std::runtime_error("Failed to parse tools: " + std::string(e.what()) + "; tools = " + tools.dump(2));
    }

    return result;
}

common_chat_continuation common_chat_continuation_parse(const common_json & value) {
    if (value.is_null()) {
        return COMMON_CHAT_CONTINUATION_NONE;
    }
    if (value.is_boolean()) {
        return value.get<bool>() ? COMMON_CHAT_CONTINUATION_AUTO : COMMON_CHAT_CONTINUATION_NONE;
    }
    if (value.is_string()) {
        auto value_str = value.get<std::string>();
        if (value_str == "reasoning_content") {
            return COMMON_CHAT_CONTINUATION_REASONING;
        }
        if (value_str == "content") {
            return COMMON_CHAT_CONTINUATION_CONTENT;
        }
    }
    throw std::invalid_argument("Invalid continue_final_message: expected a boolean, \"content\" or \"reasoning_content\"");
}

bool common_chat_verify_template(const std::string & tmpl, bool use_jinja) {
    if (use_jinja) {
        try {
            common_chat_msg msg;
            msg.role    = "user";
            msg.content = "test";

            auto tmpls = common_chat_templates_init(/* model= */ nullptr, tmpl);

            common_chat_templates_inputs inputs;
            inputs.messages = { msg };

            common_chat_templates_apply(tmpls.get(), inputs);
            return true;
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to apply template: %s\n", __func__, e.what());
            return false;
        }
    }
    llama_chat_message chat[] = {
        { "user", "test" }
    };
    const int res = llama_chat_apply_template(tmpl.c_str(), chat, 1, true, nullptr, 0);
    return res >= 0;
}

std::string common_chat_format_single(const struct common_chat_templates * tmpls,
                                      const std::vector<common_chat_msg> & past_msg,
                                      const common_chat_msg &              new_msg,
                                      bool                                 add_ass,
                                      bool                                 use_jinja) {
    common_chat_templates_inputs inputs;
    inputs.use_jinja = use_jinja;
    inputs.add_bos   = tmpls->add_bos;
    inputs.add_eos   = tmpls->add_eos;

    std::string fmt_past_msg;
    if (!past_msg.empty()) {
        inputs.messages              = past_msg;
        inputs.add_generation_prompt = false;
        fmt_past_msg                 = common_chat_templates_apply(tmpls, inputs).prompt.str();
    }
    std::ostringstream ss;
    // if the past_msg ends with a newline, we must preserve it in the formatted version
    if (add_ass && !fmt_past_msg.empty() && fmt_past_msg.back() == '\n') {
        ss << "\n";
    };
    // format chat with new_msg
    inputs.messages.push_back(new_msg);
    inputs.add_generation_prompt = add_ass;
    auto fmt_new_msg             = common_chat_templates_apply(tmpls, inputs).prompt.str();
    // get the diff part
    ss << fmt_new_msg.substr(fmt_past_msg.size(), fmt_new_msg.size() - fmt_past_msg.size());
    return ss.str();
}

std::string common_chat_format_example(const struct common_chat_templates *       tmpls,
                                       bool                                       use_jinja,
                                       const std::map<std::string, std::string> & chat_template_kwargs) {
    common_chat_templates_inputs inputs;
    inputs.use_jinja            = use_jinja;
    inputs.add_bos              = tmpls->add_bos;
    inputs.add_eos              = tmpls->add_eos;
    inputs.chat_template_kwargs = chat_template_kwargs;
    auto add_simple_msg         = [&](auto role, auto content) {
        common_chat_msg msg;
        msg.role    = role;
        msg.content = content;
        inputs.messages.push_back(msg);
    };
    add_simple_msg("system", "You are a helpful assistant");
    add_simple_msg("user", "Hello");
    add_simple_msg("assistant", "Hi there");
    add_simple_msg("user", "How are you?");
    return common_chat_templates_apply(tmpls, inputs).prompt.str();
}

#define CHATML_TEMPLATE_SRC                                                               \
    "{%- for message in messages -%}\n"                                                   \
    "  {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}\n" \
    "{%- endfor -%}\n"                                                                    \
    "{%- if add_generation_prompt -%}\n"                                                  \
    "  {{- '<|im_start|>assistant\n' -}}\n"                                               \
    "{%- endif -%}"

void common_chat_templates_free(struct common_chat_templates * tmpls) {
    delete tmpls;
}

void common_chat_templates_set_specials(struct common_chat_templates * tmpls, common_peg_tokens specials) {
    tmpls->specials = std::move(specials);
}

bool common_chat_templates_was_explicit(const struct common_chat_templates * tmpls) {
    return tmpls->has_explicit_template;
}

// renders a task template (e.g. "tts") with the given variables
static std::string common_chat_template_render(const common_chat_template & tmpl, const json & vars, const std::shared_ptr<common_tts_dicts> & tts_dicts,
                                               const common_tts_g2p & g2p = nullptr) {
    return common_arena::render([&]() -> std::string {
        jinja::context ctx(tmpl.source());
        // text normalization helpers: tts_norm_scan(), tts_norm_sub(), tts_dict() and tts_g2p(), see docs/tts-norm-patterns.md
        common_chat_tts_norm_add_builtins(ctx, tts_dicts, g2p);
        jinja::global_from_json(ctx, vars, false);
        ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(tmpl.bos_token()));
        ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(tmpl.eos_token()));
        jinja::runtime runtime(ctx);
        return jinja::runtime::gather_string_parts(runtime.execute(tmpl.prog))->as_string().str();
    });
}

// LFM3 format detection: template renders deferred tools inside <additional_tools>...</additional_tools>
static bool is_lfm3_template(const std::string & src) {
    return src.find("<additional_tools>") != std::string::npos;
}

static std::string string_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s;
}

// VibeVoice-ASR: default system prompt of the template written by the converter
static bool is_vibevoice_asr_template(const std::string & src) {
    return src.find("transcribes audio input into text output in JSON format") != std::string::npos;
}

// Qwen3-ASR: the template marks the transcript boundary with <asr_text>
static bool is_qwen3_asr_template(const std::string & src) {
    return src.find("<asr_text>") != std::string::npos;
}

// Cohere Transcribe 2: the decoder prompt, the system turn selects the transcript mode and the language
static bool is_cohere_asr_template(const std::string & src) {
    return src.find("<|startofcontext|><|startoftranscript|>") != std::string::npos;
}

// Qwen3-ASR: language code or name -> name of a supported language, empty if not supported
static std::string qwen3_asr_language_name(const std::string & language) {
    common_arena::heap_scope heap;
    static const std::map<std::string, std::string> names = {
        { "ar", "Arabic" }, { "cs", "Czech" }, { "da", "Danish" }, { "de", "German" }, { "el", "Greek" },
        { "en", "English" }, { "es", "Spanish" }, { "fa", "Persian" }, { "fi", "Finnish" }, { "fil", "Filipino" },
        { "fr", "French" }, { "hi", "Hindi" }, { "hu", "Hungarian" }, { "id", "Indonesian" }, { "it", "Italian" },
        { "ja", "Japanese" }, { "ko", "Korean" }, { "mk", "Macedonian" }, { "ms", "Malay" }, { "nl", "Dutch" },
        { "pl", "Polish" }, { "pt", "Portuguese" }, { "ro", "Romanian" }, { "ru", "Russian" }, { "sv", "Swedish" },
        { "th", "Thai" }, { "tl", "Filipino" }, { "tr", "Turkish" }, { "vi", "Vietnamese" }, { "yue", "Cantonese" },
        { "zh", "Chinese" },
    };
    // "en-US" -> "en"
    const std::string lang = string_lower(language.substr(0, language.find_first_of("-_")));
    const auto it = names.find(lang);
    if (it != names.end()) {
        return it->second;
    }
    for (const auto & [code, name] : names) {
        if (string_lower(name) == lang) {
            return name;
        }
    }
    return "";
}

// LFM3-Audio: language code -> name
static std::string lfm3_language_name(const std::string & language) {
    common_arena::heap_scope heap;
    static const std::map<std::string, std::string> names = {
        { "ar", "Arabic" }, { "da", "Danish" }, { "de", "German" }, { "el", "Greek" }, { "en", "English" },
        { "es", "Spanish" }, { "fi", "Finnish" }, { "fr", "French" }, { "he", "Hebrew" }, { "it", "Italian" },
        { "ja", "Japanese" }, { "ko", "Korean" }, { "nl", "Dutch" }, { "pl", "Polish" }, { "pt", "Portuguese" },
        { "sv", "Swedish" }, { "tr", "Turkish" }, { "zh", "Chinese" },
    };
    const auto it = names.find(string_lower(language));
    return it != names.end() ? it->second : language;
}

// LFM3-Audio: no language = auto detect
static std::string lfm3_asr_system_prompt(const std::string & language) {
    if (language.empty()) {
        return "Perform ASR.";
    }
    return "Perform ASR in " + lfm3_language_name(language) + ".";
}

common_chat_prompt_preset common_chat_get_asr_prompt(const common_chat_templates * chat_templates, const std::string & language,
                                                     double audio_length, const std::string & context) {
    common_chat_prompt_preset asr_preset;
    asr_preset.system = "";
    asr_preset.user   = "Transcribe audio to text";

    if (chat_templates && chat_templates->template_default) {
        const std::string src = chat_templates->template_default->source();
        if (is_lfm2_template(src)) {
            asr_preset.system = "Perform ASR.";
            asr_preset.user   = "";
        } else if (is_lfm3_template(src)) {
            asr_preset.system = lfm3_asr_system_prompt(language);
            asr_preset.user   = "";
            asr_preset.has_language = true;
        } else if (is_vibevoice_asr_template(src)) {
            // without the audio length the model does not know where the audio ends and loops
            const char * keys = "transcribe it with these keys: Start time, End time, Speaker ID, Content";
            if (context.empty()) {
                asr_preset.user = string_format("\nThis is a %.2f seconds audio, please %s", audio_length, keys);
            } else {
                asr_preset.user = string_format("\nThis is a %.2f seconds audio, with extra info: %s\n\nPlease %s", audio_length, context.c_str(), keys);
                asr_preset.has_context = true;
            }
            asr_preset.media_first        = true;
            asr_preset.needs_audio_length = true;
        } else if (is_qwen3_asr_template(src)) {
            // Context belongs in the system turn and the user turn is audio only.
            // A known language starts the answer, as the model would write it; else the model detects it.
            asr_preset.system       = context;
            asr_preset.user         = "";
            asr_preset.has_context  = true;
            asr_preset.has_language = true;
            const std::string name = language.empty() ? "" : qwen3_asr_language_name(language);
            if (!name.empty()) {
                asr_preset.assistant_prefix = "language " + name + "<asr_text>";
            }
        } else if (is_cohere_asr_template(src)) {
            // no language = auto detect, the model takes no context
            asr_preset.system       = "<|verbatim|><|" + (language.empty() ? std::string("unklang") : string_lower(language)) + "|>";
            asr_preset.user         = "";
            asr_preset.has_context  = true;
            asr_preset.has_language = true;
        }
    }

    return asr_preset;
}

std::string common_chat_get_tts_prompt(const common_chat_templates * chat_templates, const std::string & text,
                                       const std::string & language, const std::string & voice, const common_tts_g2p & g2p) {
    if (!chat_templates || !chat_templates->template_tts) {
        return "";
    }
    return common_chat_template_render(*chat_templates->template_tts, {
        {"messages", json::array({{{"role", "user"}, {"content", text}}})},
        {"language", language},
        {"voice",    voice},
    }, chat_templates->tts_dicts, g2p);
}

std::string common_chat_get_speech_system_prompt(const common_chat_templates * chat_templates,
                                                 const std::string & language, const std::string & voice) {
    if (!chat_templates || !chat_templates->template_default || !is_lfm3_template(chat_templates->template_default->source())) {
        return "";
    }
    // same voices as the "tts" template
    const std::string v = string_lower(voice);
    const bool has_voice = v == "female" || v == "male";
    if (language.empty() && !has_voice) {
        return "";
    }
    std::string out = "Speak";
    if (!language.empty()) {
        out += " in " + lfm3_language_name(language);
    }
    if (has_voice) {
        out += " using a " + v + " voice";
    }
    return out + ".";
}

std::string common_chat_templates_source(const struct common_chat_templates * tmpls, const std::string & variant) {
    if (!variant.empty()) {
        if (variant == "tool_use") {
            if (tmpls->template_tool_use) {
                return tmpls->template_tool_use->source();
            }
            return "";
        }
        LOG_DBG("%s: unknown template variant: %s\n", __func__, variant.c_str());
    }
    return tmpls->template_default->source();
}

common_chat_templates_ptr common_chat_templates_init(const struct llama_model * model,
                                                     const std::string &        chat_template_override,
                                                     const std::string &        bos_token_override,
                                                     const std::string &        eos_token_override) {
    std::string default_template_src;
    std::string template_tool_use_src;

    bool has_explicit_template = !chat_template_override.empty();
    if (chat_template_override.empty()) {
        GGML_ASSERT(model != nullptr);
        const auto * str = llama_model_chat_template(model, /* name */ nullptr);
        if (str) {
            default_template_src  = str;
            has_explicit_template = true;
        }
        str = llama_model_chat_template(model, /* name */ "tool_use");
        if (str) {
            template_tool_use_src = str;
            has_explicit_template = true;
        }
    } else {
        default_template_src = chat_template_override;
    }
    if (default_template_src.empty() || default_template_src == "chatml") {
        if (!template_tool_use_src.empty()) {
            default_template_src = template_tool_use_src;
        } else {
            default_template_src = CHATML_TEMPLATE_SRC;
        }
    }

    // TODO @ngxson : this is a temporary hack to prevent chat template from throwing an error
    // Ref: https://github.com/ggml-org/llama.cpp/pull/15230#issuecomment-3173959633
    if (default_template_src.find("<|channel|>") != std::string::npos
        // search for the error message and patch it
        && default_template_src.find("in message.content or") != std::string::npos) {
        string_replace_all(default_template_src,
                           "{%- if \"<|channel|>analysis<|message|>\" in message.content or "
                           "\"<|channel|>final<|message|>\" in message.content %}",
                           "{%- if false %}");
    }

    std::string token_bos = bos_token_override;
    std::string token_eos = eos_token_override;
    bool        add_bos   = false;
    bool        add_eos   = false;
    common_peg_tokens specials;
    if (model) {
        const auto * vocab     = llama_model_get_vocab(model);
        const auto   get_token = [&](llama_token token, const char * name, const char * jinja_variable_name) {
            if (token == LLAMA_TOKEN_NULL) {
                if (default_template_src.find(jinja_variable_name) != std::string::npos ||
                    template_tool_use_src.find(jinja_variable_name) != std::string::npos) {
                    LOG_WRN(
                        "common_chat_templates_init: warning: vocab does not have a %s token, jinja template won't "
                          "work as intended.\n",
                        name);
                }
                return std::string();
            }
            return common_token_to_piece(vocab, token, true);
        };
        token_bos = get_token(llama_vocab_bos(vocab), "BOS", "bos_token");
        token_eos = get_token(llama_vocab_eos(vocab), "EOS", "eos_token");
        add_bos   = llama_vocab_get_add_bos(vocab);
        add_eos   = llama_vocab_get_add_eos(vocab);
        specials  = common_peg_tokens(vocab);
    }
    common_chat_templates_ptr tmpls(new common_chat_templates());
    tmpls->has_explicit_template = has_explicit_template;
    tmpls->add_bos               = add_bos;
    tmpls->add_eos               = add_eos;
    tmpls->specials              = std::move(specials);
    try {
        tmpls->template_default = std::make_unique<common_chat_template>(default_template_src, token_bos, token_eos);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        LOG_ERR("%s: failed to initialize chat template\n", __func__);
        LOG_ERR("%s: please consider disabling jinja via --no-jinja, or using another chat template\n", __func__);
        throw e;
    }
    if (!template_tool_use_src.empty()) {
        try {
            tmpls->template_tool_use = std::make_unique<common_chat_template>(template_tool_use_src, token_bos, token_eos);
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to parse tool use chat template (ignoring it): %s\n", __func__, e.what());
        }
    }
    // task templates of the model, kept with a chat template override
    if (model) {
        if (const char * src = llama_model_chat_template(model, "tts")) {
            try {
                tmpls->template_tts = std::make_unique<common_chat_template>(src, token_bos, token_eos);
            } catch (const std::exception & e) {
                LOG_ERR("%s: failed to parse the tts chat template (ignoring it): %s\n", __func__, e.what());
            }
        }
        // dictionaries for tts_dict(), listed by name in tokenizer.tts_dicts
        tmpls->tts_dicts = std::make_shared<common_tts_dicts>();
        for (int32_t i = 0; i < llama_model_meta_arr_n(model, "tokenizer.tts_dicts"); i++) {
            const std::string name    = llama_model_meta_arr_str(model, "tokenizer.tts_dicts", i);
            const std::string key     = "tokenizer.tts_dict." + name + ".keys";
            const std::string val_key = "tokenizer.tts_dict." + name + ".values";
            const int32_t     n       = llama_model_meta_arr_n(model, key.c_str());
            if (n < 0 || llama_model_meta_arr_n(model, val_key.c_str()) != n) {
                LOG_ERR("%s: the tts dictionary '%s' has no value for each of its keys (ignoring it)\n", __func__, name.c_str());
                continue;
            }
            auto & dict = (*tmpls->tts_dicts)[name];
            dict.keys.reserve(n);
            dict.values.reserve(n);
            for (int32_t j = 0; j < n; j++) {
                dict.keys.emplace_back(llama_model_meta_arr_str(model, key.c_str(), j));
                dict.values.emplace_back(llama_model_meta_arr_str(model, val_key.c_str(), j));
            }
        }
    }
    return tmpls;
}

const char * common_chat_format_name(common_chat_format format) {
    switch (format) {
        case COMMON_CHAT_FORMAT_CONTENT_ONLY:
            return "Content-only";
        case COMMON_CHAT_FORMAT_PEG_SIMPLE:
            return "peg-simple";
        case COMMON_CHAT_FORMAT_PEG_NATIVE:
            return "peg-native";
        case COMMON_CHAT_FORMAT_PEG_GEMMA4:
            return "peg-gemma4";
        case COMMON_CHAT_FORMAT_PEG_MINIMAX_M3:
            return "peg-minimax-m3";
        default:
            throw std::runtime_error("Unknown chat format");
    }
}

const char * common_reasoning_format_name(common_reasoning_format format) {
    switch (format) {
        case COMMON_REASONING_FORMAT_NONE:
            return "none";
        case COMMON_REASONING_FORMAT_AUTO:
            return "auto";
        case COMMON_REASONING_FORMAT_DEEPSEEK:
            return "deepseek";
        case COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY:
            return "deepseek-legacy";
        default:
            throw std::runtime_error("Unknown reasoning format");
    }
}

common_reasoning_format common_reasoning_format_from_name(const std::string & format) {
    if (format == "none") {
        return COMMON_REASONING_FORMAT_NONE;
    }
    if (format == "auto") {
        return COMMON_REASONING_FORMAT_AUTO;
    }
    if (format == "deepseek") {
        return COMMON_REASONING_FORMAT_DEEPSEEK;
    }
    if (format == "deepseek-legacy") {
        return COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY;
    }
    throw std::runtime_error("Unknown reasoning format: " + format);
}

static_assert(COMMON_CHAT_MARK_INPUT == jinja::MARK_INPUT, "bit 0 must be the jinja input mark");

// distinct texts of the media_marker parts
// the caller must use a marker that user text cannot contain, e.g. a random string for each request
static std::vector<std::string> chat_collect_media_markers(const std::vector<common_chat_msg> & msgs) {
    std::vector<std::string> markers;
    for (const auto & msg : msgs) {
        for (const auto & part : msg.content_parts) {
            if (part.type == "media_marker" && std::find(markers.begin(), markers.end(), part.text) == markers.end()) {
                markers.push_back(part.text);
            }
        }
    }
    return markers;
}

// split text at each marker, the marker gets COMMON_CHAT_MARK_MEDIA
static void chat_split_media_markers(const std::string & text, uint32_t mark, const std::vector<std::string> & markers,
                                     const std::function<void(std::string, uint32_t)> & out) {
    size_t start = 0;
    while (true) {
        size_t pos = std::string::npos;
        const std::string * hit = nullptr;
        for (const auto & m : markers) {
            const size_t p = text.find(m, start);
            if (p < pos) {
                pos = p;
                hit = &m;
            }
        }
        if (hit == nullptr) {
            break;
        }
        if (pos > start) {
            out(text.substr(start, pos - start), mark);
        }
        out(*hit, mark | COMMON_CHAT_MARK_INPUT | COMMON_CHAT_MARK_MEDIA);
        start = pos + hit->size();
    }
    // start == 0: no marker, keep the part as-is (even if empty)
    if (start == 0 || start < text.size()) {
        out(text.substr(start), mark);
    }
}

static void chat_mark_media(const jinja::value & val, const std::vector<std::string> & markers) {
    if (jinja::is_val<jinja::value_string>(val)) {
        auto & str = std::static_pointer_cast<jinja::value_string_t>(val)->val_str;
        std::vector<jinja::string_part> parts;
        for (const auto & part : str.parts) {
            chat_split_media_markers(part.val, part.mark, markers, [&](std::string text, uint32_t mark) {
                parts.push_back({ mark, std::move(text) });
            });
        }
        str.parts = std::move(parts);
    } else if (jinja::is_val<jinja::value_array>(val)) {
        for (const auto & item : val->as_array()) {
            chat_mark_media(item, markers);
        }
    } else if (jinja::is_val<jinja::value_object>(val)) {
        for (const auto & kv : val->as_ordered_object()) {
            chat_mark_media(kv.second, markers);
        }
    }
}

common_chat_prompt common_chat_template_direct_apply_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override,
    const std::optional<json> & tools_override,
    const std::optional<json> & additional_context) {
    // the render's values and the input json live in the thread's arena, reset when the render ends
    const auto rendered = common_arena::render([&]() {
        jinja::context ctx(tmpl.source());

        // messages_override is already built for this template, do not touch its content parts
        json inp = json{
            {"messages", messages_override.has_value()
                ? *messages_override
                : messages_inp_normalizer(tmpl.original_caps()).normalize(inputs.messages)},
            {"bos_token", tmpl.bos_token()},
            {"eos_token", tmpl.eos_token()},
            {"enable_thinking", inputs.enable_thinking},
        };
        if (tools_override.has_value() || !inputs.tools.empty()) {
            inp["tools"] = tools_override.has_value() ? *tools_override : inputs.tools;
        }
        if (inputs.extra_context.is_object()) {
            // TODO: do we need to merge, or replacing is fine?
            for (const auto & [k, v] : inputs.extra_context.items()) {
                inp[k] = v;
            }
        }
        if (additional_context.has_value()) {
            // TODO: merge properly instead of overwriting (matching old behavior)
            for (const auto & [k, v] : additional_context->items()) {
                inp[k] = v;
            }
        }
        if (inputs.add_generation_prompt) {
            inp["add_generation_prompt"] = true;
        }
        if (inp.contains("preserve_reasoning") && inp["preserve_reasoning"].is_boolean()) {
            bool enabled = inp["preserve_reasoning"].get<bool>();
            jinja::caps_apply_preserve_reasoning(ctx, enabled);
        }
        if (inp.contains("reasoning_effort") && inp["reasoning_effort"].is_string() && !inp["reasoning_effort"].empty()) {
            std::string reasoning_effort = inp["reasoning_effort"].get<std::string>();
            jinja::caps_apply_reasoning_effort(ctx, reasoning_effort);
        }

        jinja::global_from_json(ctx, inp, inputs.mark_input);
        if (!inputs.media_markers.empty()) {
            chat_mark_media(ctx.get_val("messages"), inputs.media_markers);
        }

        // bos/eos come from the model, not from the user
        ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(tmpl.bos_token()));
        ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(tmpl.eos_token()));

        // render
        jinja::runtime runtime(ctx);
        const jinja::value results = runtime.execute(tmpl.prog);
        auto parts = jinja::runtime::gather_string_parts(results);

        std::vector<common_chat_prompt_part> out;
        out.reserve(parts->val_str.parts.size());
        for (auto & part : parts->val_str.parts) {
            out.push_back({ std::move(part.val), part.mark });
        }
        return out;
    });

    common_chat_prompt result;
    result.parts = std::move(rendered);

    // TODO: improve this later
    if (inputs.add_bos && !result.parts.empty()) {
        auto & first = result.parts.front();
        if (!first.is_input() && string_starts_with(first.text, tmpl.bos_token())) {
            first.text.erase(0, tmpl.bos_token().size());
        }
    }
    if (inputs.add_eos && !result.parts.empty()) {
        auto & last = result.parts.back();
        if (!last.is_input() && string_ends_with(last.text, tmpl.eos_token())) {
            last.text.resize(last.text.size() - tmpl.eos_token().size());
        }
    }
    return result;
}

common_chat_prompt common_chat_template_direct_apply(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs) {
    return common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt);
}

std::string common_chat_template_generation_prompt_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override,
    const std::optional<json> & tools_override,
    const std::optional<json> & additional_context) {

    autoparser::generation_params params = inputs;
    params.add_generation_prompt = false;
    params.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
    std::string no_gen_prompt    = common_chat_template_direct_apply_impl(tmpl, params, messages_override, tools_override, additional_context).str();
    params.add_generation_prompt = true;
    std::string gen_prompt       = common_chat_template_direct_apply_impl(tmpl, params, messages_override, tools_override, additional_context).str();

    size_t prefix_len = 0;
    size_t min_size = std::min(no_gen_prompt.size(), gen_prompt.size());
    while (prefix_len < min_size && no_gen_prompt[prefix_len] == gen_prompt[prefix_len]) {
        prefix_len++;
    }
    return gen_prompt.substr(prefix_len);
}

std::string common_chat_template_generation_prompt(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs) {
    return common_chat_template_generation_prompt_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt);
}

namespace workaround {

static void map_developer_role_to_system(json & messages) {
    for (auto & message : messages) {
        if (message.contains("role")) {
            if (message["role"] == "developer") {
                message["role"] = "system";
            }
        }
    }
}


// if first message is system and template does not support it, merge it with next message
static void system_message_not_supported(json & messages) {
    if (!messages.empty() && messages.front().at("role") == "system") {
        if (messages.size() > 1) {
            LOG_DBG("Merging system prompt into next message\n");
            auto & first_msg = messages.front();
            auto & second_msg = messages[1];
            second_msg["content"] = first_msg.at("content").get<std::string>()
                + "\n" + second_msg.at("content").get<std::string>();
            messages.erase(0);
        } else {
            LOG_WRN("Removing system prompt due to template not supporting system role\n");
            messages.erase(0);
        }
    }
}

static void requires_non_null_content(json & messages) {
    GGML_ASSERT(messages.is_array());
    for (auto & message : messages) {
        if (message.contains("tool_calls") && !message.contains("content")) {
            message["content"] = "";
        }
    }
}

static void func_args_not_string(json & messages) {
    GGML_ASSERT(messages.is_array());
    for (auto & message : messages) {
        if (message.contains("tool_calls")) {
            for (auto & tool_call : message["tool_calls"]) {
                if (tool_call.contains("function") && tool_call["function"].contains("arguments")) {
                    auto & args = tool_call["function"]["arguments"];
                    if (args.is_string()) {
                        // a past call with malformed arguments must not refuse the whole conversation:
                        // keep the text, as an object because templates reject string arguments
                        try {
                            args = json::parse(args.get<std::string>());
                        } catch (const std::exception & e) {
                            LOG_WRN("keeping tool call arguments that are not JSON as {\"_raw\": ...}: %s\n", e.what());
                            args = json{{"_raw", args.get<std::string>()}};
                        }
                    }
                }
            }
        }
    }
}

// Trim leading/trailing whitespace from message contents before rendering. This
// has to run on the messages (not on the rendered JSON) because templates with
// string-only content caps concatenate typed content parts into a single string
// during rendering, after which the per-part whitespace can no longer be reached.
// Both the plain string content and the text of typed content parts are trimmed.
static void trim_all_content(std::vector<common_chat_msg> & messages) {
    for (auto & message : messages) {
        message.content           = trim_whitespace(message.content);
        message.reasoning_content = trim_whitespace(message.reasoning_content);
        for (auto & part : message.content_parts) {
            if (part.type == "text") {
                part.text = trim_whitespace(part.text);
            }
        }
    }
}

}

void common_chat_tool_choice::apply_prompt_hint(common_json & messages) const {
    const auto hint = prompt_hint();
    if (hint.empty()) {
        return;
    }
    const auto last_user = std::find_if(messages.rbegin(), messages.rend(), [](const json & message) {
        return message.at("role") == "user";
    });
    if (last_user == messages.rend()) {
        return;
    }
    auto & content = last_user->at("content");
    auto * target  = &content;
    if (content.is_array()) {
        if (content.empty() || content.back().at("type") != "text") {
            content.push_back({{"type", "text"}, {"text", hint}});
            return;
        }
        target = &content.back().at("text");
    } else if (!content.is_string()) {
        return;
    }

    const auto text = target->get<std::string>();
    *target = text.empty() ? hint : text + "\n\n" + hint;
}

static json common_chat_extra_context() {
    json ctx = json::object();
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    std::string datetime_str = format_time(now, "%b %d %Y");
    std::string date_str = format_time(now, "%d %b %Y");
    ctx["datetime"] = datetime_str;
    ctx["date_string"] = date_str;
    return ctx;
}

// Pick the dedicated dialect for a template, or null for the autoparser.
// Order matters: the first match wins, and later checks assume the earlier ones did not match.
static std::unique_ptr<common_chat_dialect> common_chat_template_detect_dialect(const common_chat_template & tmpl) {
    using common_chat_dialect_fn = std::unique_ptr<common_chat_dialect> (*)(const common_chat_template &);
    static const common_chat_dialect_fn dialects[] = {
        common_chat_dialect_apertus_1_5,
        common_chat_dialect_ministral_3,
        common_chat_dialect_llm_jp_harmony,
        common_chat_dialect_harmony_xml,
        common_chat_dialect_gpt_oss,
        common_chat_dialect_muse,
        common_chat_dialect_olala,
        common_chat_dialect_functionary_v3_2,
        common_chat_dialect_kimi_k2,
        common_chat_dialect_kimi_k3,
        common_chat_dialect_k2_horizon,
        common_chat_dialect_ling3,
        common_chat_dialect_cohere2moe,
        common_chat_dialect_lfm2,
        common_chat_dialect_gigachat_v3,
        common_chat_dialect_minimax_m3,
        common_chat_dialect_deepseek_v3_2,
        common_chat_dialect_gemma4,
        common_chat_dialect_minicpm5,
        common_chat_dialect_translate_gemma,
        common_chat_dialect_qwen3_coder,
        common_chat_dialect_inkling,
    };

    for (auto fn : dialects) {
        if (auto dialect = fn(tmpl)) {
            if (dialect->name()) {
                LOG_DBG("Using specialized template: %s\n", dialect->name());
            }
            return dialect;
        }
    }

    return nullptr;
}

common_chat_template::common_chat_template(const std::string & src, const std::string & bos_token, const std::string & eos_token) {
    jinja::lexer lexer;
    auto lexer_res = lexer.tokenize(src);
    this->prog = jinja::parse_from_tokens(lexer_res);

    this->src = lexer_res.source;
    this->bos_tok = bos_token;
    this->eos_tok = eos_token;

    this->caps = jinja::caps_get(prog);
    // LOG_INF("%s: caps:\n%s\n", __func__, this->caps.to_string().c_str());

    this->dialect = common_chat_template_detect_dialect(*this);
    if (this->dialect) {
        this->dialect->adjust_caps(this->caps);
        return;
    }

    // The analysis depends only on the template, so run it once here instead of on every apply.
    // A failure is kept for apply to report, so a bad template still loads like it did before.
    try {
        analysis = std::make_unique<autoparser::autoparser>();
        analysis->analyze_template(*this);
    } catch (const std::exception & e) {
        analysis.reset();
        analysis_error = e.what();
    }
}

common_chat_template::~common_chat_template() = default;
common_chat_template::common_chat_template(common_chat_template &&) = default;
common_chat_template & common_chat_template::operator=(common_chat_template &&) = default;

static common_chat_params common_chat_templates_apply_jinja(const struct common_chat_templates *        tmpls,
                                                            const struct common_chat_templates_inputs & inputs) {
    autoparser::generation_params params;
    params.tools = common_chat_tools_to_json_oaicompat(inputs.tools);
    const auto & tmpl =
        params.tools.is_array() && tmpls->template_tool_use ? *tmpls->template_tool_use : *tmpls->template_default;
    const auto & src             = tmpl.source();
    const auto & caps            = tmpl.original_caps();
    std::vector<common_chat_msg>        trimmed_messages;
    const std::vector<common_chat_msg> * messages_to_render = &inputs.messages;
    if (src.find("You have access to the following functions in JSONSchema format") != std::string::npos) {
        // StepFun: trim message contents (including typed content parts) before rendering,
        // otherwise leftover whitespace drives the model into reasoning loops (issue #24181)
        trimmed_messages   = inputs.messages;
        workaround::trim_all_content(trimmed_messages);
        messages_to_render = &trimmed_messages;
    }
    params.media_markers = chat_collect_media_markers(*messages_to_render);
    params.messages              = src.find("｜DSML｜ calls>") != std::string::npos ?
                                       render_message_to_json_deepseek_v4_1(*messages_to_render, tmpl.original_caps()) :
                                       render_message_to_json(*messages_to_render, tmpl.original_caps());
    params.tool_choice           = inputs.tool_choice;
    params.reasoning_format      = inputs.reasoning_format;
    params.enable_thinking       = inputs.enable_thinking;
    params.grammar               = inputs.grammar;
    params.now                   = inputs.now;
    params.add_generation_prompt = inputs.add_generation_prompt;
    params.add_bos               = tmpls->add_bos;
    params.add_eos               = tmpls->add_eos;
    params.specials              = tmpls->specials;
    params.tool_grammar_lazy     = inputs.tool_grammar_lazy;
    params.tool_none_strip       = inputs.tool_none_strip;

    params.continue_final_message = inputs.continue_final_message;
    if (params.continue_final_message != COMMON_CHAT_CONTINUATION_NONE) {
        params.add_generation_prompt = false;

        if (!inputs.messages.empty()) {
            // Render messages[:-1] and store continuation message separately
            params.continue_msg = inputs.messages.back();
            params.messages.erase(params.messages.size() - 1);
        }

        if (params.continue_final_message == COMMON_CHAT_CONTINUATION_AUTO && !inputs.messages.empty()) {
            // Resolve based on message content
            params.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
            if (!params.continue_msg.reasoning_content.empty() &&
                params.continue_msg.content.empty() &&
                params.continue_msg.content_parts.empty()) {
                params.continue_final_message = COMMON_CHAT_CONTINUATION_REASONING;
            }
        }
    }

    if (src.find("<|channel|>") == std::string::npos) {
        // map developer to system for all models except for GPT-OSS
        workaround::map_developer_role_to_system(params.messages);
    }

    if (!tmpl.original_caps().supports_system_role) {
        workaround::system_message_not_supported(params.messages);
    }

    if (tmpl.original_caps().supports_tool_calls) {
        // some templates will require the content field in tool call messages
        // to still be non-null, this puts an empty string everywhere where the
        // content field is null
        workaround::requires_non_null_content(params.messages);
    }

    if (tmpl.original_caps().supports_object_arguments) {
        workaround::func_args_not_string(params.messages);
    }

    params.extra_context = common_chat_extra_context();
    for (auto el : inputs.chat_template_kwargs) {
        params.extra_context[el.first] = json::parse(el.second);
    }

    if (!inputs.json_schema.empty()) {
        params.json_schema = json::parse(inputs.json_schema);
    }

    params.parallel_tool_calls = inputs.parallel_tool_calls;

    if (params.tools.is_array()) {
        if (params.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && !params.grammar.empty()) {
            throw std::runtime_error("Cannot specify grammar with tools");
        }
        if (caps.supports_tool_calls && !caps.supports_tools) {
            LOG_WRN(
                "Template supports tool calls but does not natively describe tools. The fallback behaviour used may "
                "produce bad results, inspect prompt w/ --verbose & consider overriding the template.\n");
        }
    }

    if (inputs.force_pure_content) {
        LOG_WRN("Forcing pure content template, will not render reasoning or tools separately.");
        // Create the result structure
        common_chat_params data;
        auto params_copy               = params;
        params_copy.reasoning_format   = COMMON_REASONING_FORMAT_NONE;
        data.prompt                    = common_chat_template_direct_apply_impl(tmpl, params_copy);
        data.generation_prompt         = common_chat_template_generation_prompt_impl(tmpl, params);
        data.format                    = COMMON_CHAT_FORMAT_PEG_NATIVE;
        data.parser                    = build_chat_peg_parser([&data](common_chat_peg_builder &p) {
            return p.literal(data.generation_prompt) << p.content(p.rest());
        });
        return data;
    }

    if (params.add_generation_prompt && inputs.prompt_hints && params.tools.is_array() && !params.tools.empty()) {
        params.tool_choice.apply_prompt_hint(params.messages);
    }

    if (tmpl.dialect) {
        return tmpl.dialect->init(tmpl, params);
    }

    if (!tmpl.analysis) {
        throw std::invalid_argument("Unable to generate parser for this template. Automatic parser generation failed: " + tmpl.analysis_error);
    }

    try {
        LOG_DBG("%s: using differential autoparser\n", __func__);
        const auto & autoparser = *tmpl.analysis;
        auto auto_params = autoparser::peg_generator::generate_parser(tmpl, params, autoparser);

        common_chat_msg_delimiters delimiters;
        if (!autoparser.assistant_start.empty()) {
            delimiters.add(COMMON_CHAT_ROLE_ASSISTANT, autoparser.assistant_start);
        }
        if (!autoparser.user_start.empty()) {
            delimiters.add(COMMON_CHAT_ROLE_USER, autoparser.user_start);
        }

        auto_params.message_delimiters = std::move(delimiters);

        auto_params.supports_thinking = autoparser.reasoning.mode != autoparser::reasoning_mode::NONE;
        if (auto_params.supports_thinking) {
            auto_params.thinking_start_tag = trim_whitespace(autoparser.reasoning.start);
            auto end_tag = trim_whitespace(autoparser.reasoning.end);
            if (!end_tag.empty()) {
                auto_params.thinking_end_tags = {std::move(end_tag)};
            }
        }
        const auto & arena = auto_params.parser;
        LOG_DBG("%s: generated parser:\n%s\n\nparser generation prompt: %s\n", __func__, arena.dump(arena.root()).c_str(), auto_params.generation_prompt.c_str());
        return auto_params;
    } catch (const std::exception & e) {
        throw std::invalid_argument(std::string("Unable to generate parser for this template. Automatic parser generation failed: ") + e.what());
    }
}

// Legacy template route (adhoc C++ implementation of known templates), forward to llama_chat_apply_template.
static common_chat_params common_chat_templates_apply_legacy(const struct common_chat_templates *        tmpls,
                                                             const struct common_chat_templates_inputs & inputs) {
    size_t                          alloc_size = 0;
    std::vector<llama_chat_message> chat;
    std::vector<std::string>        contents;

    const std::vector<std::string> media_markers = chat_collect_media_markers(inputs.messages);

    for (const auto & msg : inputs.messages) {
        auto content = msg.content;
        for (const auto & part : msg.content_parts) {
            if (part.type != "text" && part.type != "media_marker") {
                LOG_WRN("Ignoring non-text content part: %s\n", part.type.c_str());
                continue;
            }
            if (!content.empty()) {
                content += "\n";
                ;
            }
            content += part.text;
        }
        contents.emplace_back(std::move(content));
    }
    for (size_t i = 0; i < contents.size(); ++i) {
        const auto & msg     = inputs.messages[i];
        const auto & content = contents[i];
        chat.push_back({ msg.role.c_str(), content.c_str() });
        size_t msg_size = msg.role.size() + content.size();
        alloc_size += msg_size + (msg_size / 4);  // == msg_size * 1.25 but avoiding float ops
    }

    std::vector<char> buf(alloc_size);

    // run the first time to get the total output length
    const auto & src = tmpls->template_default->source();
    int32_t      res = llama_chat_apply_template(src.c_str(), chat.data(), chat.size(), inputs.add_generation_prompt,
                                                 buf.data(), buf.size());

    // error: chat template is not supported
    if (res < 0) {
        // if the custom "tmpl" is not supported, we throw an error
        // this is a bit redundant (for good), since we're not sure if user validated the custom template with llama_chat_verify_template()
        throw std::runtime_error("this custom template is not supported, try using --jinja");
    }

    // if it turns out that our buffer is too small, we resize it
    if ((size_t) res > buf.size()) {
        buf.resize(res);
        res = llama_chat_apply_template(src.c_str(), chat.data(), chat.size(), inputs.add_generation_prompt, buf.data(),
                                        buf.size());
    }

    // for safety, we check the result again
    if (res < 0 || (size_t) res > buf.size()) {
        throw std::runtime_error("failed to apply chat template, try using --jinja");
    }

    common_chat_params params;
    if (media_markers.empty()) {
        params.prompt = common_chat_prompt(std::string(buf.data(), res));
    } else {
        chat_split_media_markers(std::string(buf.data(), res), 0, media_markers, [&](std::string text, uint32_t mark) {
            params.prompt.parts.push_back({ std::move(text), mark });
        });
    }
    if (!inputs.json_schema.empty()) {
        params.grammar = json_schema_to_grammar(json::parse(inputs.json_schema));
    } else {
        params.grammar = inputs.grammar;
    }
    return params;
}

// the parsers append the continued message to the prompt as part of generation_prompt, with mark 0
// mark its reasoning and content as input again
static void chat_mark_continuation(common_chat_prompt & prompt, const std::string & generation_prompt, const common_chat_msg & msg) {
    if (prompt.parts.empty() || generation_prompt.empty()) {
        return;
    }
    auto & last = prompt.parts.back();
    if (last.mark != 0 || !string_ends_with(last.text, generation_prompt)) {
        return;
    }

    // find the spans from the end: [tmpl] reasoning [tmpl] content [tmpl]
    struct span {
        size_t pos;
        size_t len;
    };
    std::deque<span> spans;
    size_t end = generation_prompt.size();
    for (const std::string & text : { msg.render_content(), msg.reasoning_content }) {
        if (text.empty() || end < text.size()) {
            continue;
        }
        const size_t pos = generation_prompt.rfind(text, end - text.size());
        if (pos != std::string::npos) {
            spans.push_front({ pos, text.size() });
            end = pos;
        }
    }
    if (spans.empty()) {
        return;
    }

    last.text.resize(last.text.size() - generation_prompt.size());
    if (last.text.empty()) {
        prompt.parts.pop_back();
    }
    size_t start = 0;
    for (const auto & s : spans) {
        prompt.append(generation_prompt.substr(start, s.pos - start));
        prompt.append(generation_prompt.substr(s.pos, s.len), COMMON_CHAT_MARK_INPUT);
        start = s.pos + s.len;
    }
    prompt.append(generation_prompt.substr(start));
}

common_chat_params common_chat_templates_apply(const struct common_chat_templates *        tmpls,
                                               const struct common_chat_templates_inputs & inputs) {
    GGML_ASSERT(tmpls != nullptr);
    if (!inputs.use_jinja) {
        return common_chat_templates_apply_legacy(tmpls, inputs);
    }
    auto params = common_chat_templates_apply_jinja(tmpls, inputs);
    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && !inputs.messages.empty()) {
        chat_mark_continuation(params.prompt, params.generation_prompt, inputs.messages.back());
    }
    return params;
}

std::string common_chat_prompt::str() const {
    if (parts.size() == 1) {
        return parts[0].text;
    }
    size_t len = 0;
    for (const auto & part : parts) {
        len += part.text.size();
    }
    std::string out;
    out.reserve(len);
    for (const auto & part : parts) {
        out += part.text;
    }
    return out;
}

void common_chat_prompt::append(const std::string & text, uint32_t mark) {
    if (text.empty()) {
        return;
    }
    if (!parts.empty() && parts.back().mark == mark) {
        parts.back().text += text;
    } else {
        parts.push_back({text, mark});
    }
}

void common_chat_prompt::replace_last(const std::string & from, const std::string & to) {
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
        if (it->is_input()) {
            continue;
        }
        size_t pos = it->text.rfind(from);
        if (pos != std::string::npos) {
            it->text.replace(pos, from.size(), to);
            return;
        }
    }
}

void common_chat_input::append(const std::string & piece, llama_token token) {
    if (piece.empty()) {
        return;
    }
    tokens.push_back(token);
    tokens.resize(tokens.size() + piece.size() - 1, LLAMA_TOKEN_NULL);
    text += piece;
}

void common_chat_input::append(const common_chat_input & chunk) {
    tokens.insert(tokens.end(), chunk.tokens.begin(), chunk.tokens.end());
    text += chunk.text;
}

void common_chat_input::truncate(size_t pos) {
    if (pos < text.size()) {
        text.erase(pos);
        tokens.resize(pos);
    }
}

common_chat_input common_chat_input::substr(size_t pos, size_t n) const {
    common_chat_input out;
    out.text = text.substr(pos, n);
    out.tokens.assign(tokens.begin() + pos, tokens.begin() + pos + out.size());
    return out;
}

void common_chat_input::prepend(const std::string & prefix) {
    tokens.insert(tokens.begin(), prefix.size(), LLAMA_TOKEN_NULL);
    text = prefix + text;
}

void common_chat_input::prepend(const common_chat_input & prefix) {
    tokens.insert(tokens.begin(), prefix.tokens.begin(), prefix.tokens.end());
    text = prefix.text + text;
}

common_chat_input common_chat_input_tokenize(const llama_vocab * vocab, const std::string & text) {
    common_chat_input input;
    auto tokens = common_tokenize(vocab, text, false, true);
    for (size_t i = 0; i < tokens.size(); i++) {
        std::string piece = common_token_to_piece(vocab, tokens[i], true);
        if (i == 0 && std::isspace(piece[0]) && !std::isspace(text[0])) {
            // Some tokenizers will add a space before the first special token, need to exclude
            continue;
        }
        input.append(piece, tokens[i]);
    }
    if (input.text != text) {
        // the pieces do not give back the same text, keep the text without tokens
        LOG_WRN("%s: token pieces do not match the text, parsing without token ids\n", __func__);
        return common_chat_input(text);
    }
    return input;
}

static const common_peg_arena & chat_content_only_parser() {
    common_arena::heap_scope heap;
    static const common_peg_arena content_only =
        build_chat_peg_parser([](common_chat_peg_builder & p) { return p.content(p.rest()) + p.end(); });
    return content_only;
}

common_chat_msg common_chat_parse(const common_chat_input &         input,
                                  bool                              is_partial,
                                  const common_chat_parser_params & params) {
    return common_chat_peg_parse(params.parser, input, is_partial, params);
}

common_chat_msg common_chat_peg_parse(const common_peg_arena &          src_parser,
                                      const common_chat_input &         input,
                                      bool                              is_partial,
                                      const common_chat_parser_params & params) {
    // both branches must be lvalues, a temporary here would copy the arena on every call
    const common_peg_arena & parser = src_parser.empty() ? chat_content_only_parser() : src_parser;

    if (src_parser.empty()) {
        // the logger writes what it is given and adds nothing, so a record without its own newline glues the
        // next one - from whatever thread writes it - onto this line. Log consumers anchor on the record's
        // start, so a swallowed record is a hole in the log: this one lands in the middle of every decode
        LOG_DBG("No parser definition detected, assuming pure content parser.\n");
    }

    common_chat_input effective_input = input;
    effective_input.prepend(params.generation_prompt);

    //LOG_DBG("Parsing PEG input with format %s: %s\n", common_chat_format_name(params.format), effective_input.text.c_str());

    common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_LENIENT;
    if (!is_partial) {
        flags |= COMMON_PEG_PARSE_FLAG_COMPLETE;
    }
    if (params.debug) {
        flags |= COMMON_PEG_PARSE_FLAG_DEBUG;
    }

    common_peg_parse_context ctx(std::move(effective_input.text), std::move(effective_input.tokens), flags);
    auto result = parser.parse(ctx);

    if (result.fail()) {
        // During partial parsing, return partial results if any AST nodes were captured
        // This allows streaming to work correctly for formats like FUNC_MARKDOWN_CODE_BLOCK
        if (is_partial && result.end > 0) {
            // Try to extract any partial results from what was successfully parsed
            common_chat_msg msg;
            msg.role = "assistant";
            std::unique_ptr<common_chat_peg_mapper> mapper;
            if (params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
                mapper = std::make_unique<common_chat_peg_gemma4_mapper>(msg);
            } else if (params.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
                mapper = std::make_unique<common_chat_peg_minimax_m3_mapper>(msg);
            } else {
                mapper = std::make_unique<common_chat_peg_mapper>(msg);
            }
            mapper->from_ast(ctx.ast, result);

            if (ctx.is_debug()) {
                fprintf(stderr, "\nAST for partial parse (fail):\n%s\n", ctx.ast.dump().c_str());
                fflush(stderr);
            }
            return msg;
        }
        LOG_WRN("%s: unparsed %s output: %s\n", __func__, common_chat_format_name(params.format), ctx.input.substr(result.end).c_str());
        LOG_DBG("%s: full %s output triggering error:\n=== BEGIN ===\n%s\n=== END ===\n", __func__, common_chat_format_name(params.format), ctx.input.c_str());
        throw std::runtime_error(std::string("The model produced output that does not match the expected ") + common_chat_format_name(params.format) + " format");
    }

    common_chat_msg msg;
    msg.role = "assistant";

    std::unique_ptr<common_chat_peg_mapper> mapper;
    if (params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
        mapper = std::make_unique<common_chat_peg_gemma4_mapper>(msg);
    } else if (params.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
        mapper = std::make_unique<common_chat_peg_minimax_m3_mapper>(msg);
    } else {
        mapper = std::make_unique<common_chat_peg_mapper>(msg);
    }
    mapper->from_ast(ctx.ast, result);

    if (ctx.is_debug()) {
        fprintf(stderr, "\nAST for %s parse:\n%s\n", is_partial ? "partial" : "full", ctx.ast.dump().c_str());
        fflush(stderr);
    }

    if (!is_partial) {
        LOG_DBG("Parsed message: %s\n", common_chat_msgs_to_json_oaicompat({ msg }).at(0).dump().c_str());
    }
    return msg;
}

size_t common_chat_session::message_start_chars(size_t k) const {
    if (k == 0 || tmpls == nullptr || prompt_parts.parts.empty()) {
        return 0;
    }
    const std::string full = prompt_parts.str();
    common_chat_templates_inputs in = inputs;
    in.messages.assign(inputs.messages.begin(), inputs.messages.begin() + std::min(k, inputs.messages.size()));
    in.add_generation_prompt = false;
    const std::string past = common_chat_templates_apply(tmpls, in).prompt.str();
    size_t chars = 0;
    while (chars < past.size() && chars < full.size() && past[chars] == full[chars]) {
        chars++;
    }
    return chars;
}

// [spans] the turn offsets from renders whose long strings are stubs: a stub keeps the string's first and last bytes
// around a tag naming its content, so a prefix render costs the template's work and not the conversation's bytes.
// The stub render is compared with the full render where each input part that is a whole long string reads as its
// stub; an offset that falls inside an input part is not trusted and is found by the real render instead
static const std::string & span_stub_tag() {
    common_arena::heap_scope heap;
    static const std::string tag = [] {
        std::random_device rd;
        char buf[40];
        snprintf(buf, sizeof(buf), "~~span%08x%08x:", rd(), rd());
        return std::string(buf);
    }();
    return tag;
}

static constexpr size_t SPAN_STUB_MIN = 512; // strings up to this size are rendered as they are
static constexpr size_t SPAN_STUB_END = 64;

static std::string span_stub(const std::string & s) {
    size_t h = SPAN_STUB_END;
    while (h > 0 && ((unsigned char) s[h] & 0xC0) == 0x80) {
        h--;
    }
    size_t t = s.size() - SPAN_STUB_END;
    while (t < s.size() && ((unsigned char) s[t] & 0xC0) == 0x80) {
        t++;
    }
    char id[24];
    snprintf(id, sizeof(id), "%016llx~~", (unsigned long long) std::hash<std::string>{}(s));
    std::string out;
    out.reserve(h + span_stub_tag().size() + sizeof(id) + (s.size() - t));
    out.append(s, 0, h);
    out += span_stub_tag();
    out += id;
    out.append(s, t, std::string::npos);
    return out;
}

static std::atomic<uint64_t> g_span_real_renders{0};

uint64_t common_chat_span_real_renders() {
    return g_span_real_renders.load(std::memory_order_relaxed);
}

static bool span_stub_verify() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_CHAT_SPANS_VERIFY");
        return e != nullptr && atoi(e) > 0;
    }();
    return v;
}

static bool span_stub_on() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_CHAT_SPANS_STUB");
        return e == nullptr || atoi(e) > 0;
    }();
    return v;
}

namespace {
// the full render with its long input strings read as stubs, and where each part starts in both
struct span_stub_view {
    bool                ok = false;
    std::string         text;   // the full render, stubs in place of the long input strings
    std::vector<size_t> v_start; // part starts in text
    std::vector<size_t> f_start; // part starts in the real render
    std::vector<uint8_t> kind;   // 0 template text, 1 input as it is, 2 stubbed input
    size_t              f_size = 0;

    // the real render's offset of offset c of a stub render, npos when it falls inside an input part
    size_t map(size_t c) const {
        if (c >= text.size()) {
            return c == text.size() ? f_size : std::string::npos;
        }
        const size_t i = std::upper_bound(v_start.begin(), v_start.end(), c) - v_start.begin() - 1;
        if (kind[i] != 0 && c != v_start[i]) {
            return std::string::npos;
        }
        return f_start[i] + (c - v_start[i]);
    }
};
}

static int32_t chat_head_min() {
    // LLAMA_CHAT_HEAD_MIN overrides the floor (tests run models whose whole context is smaller than it)
    static const int32_t n = [] {
        const char * env = getenv("LLAMA_CHAT_HEAD_MIN");
        return env != nullptr ? std::max(1, atoi(env)) : 512;
    }();
    return n;
}

void common_chat_session::count_spans(const std::function<int32_t(size_t chars)> & count_raw) const {
    const common_chat_span_chars & sc = span_chars;
    // the same offset is often asked twice (the preamble end is the first user turn): counted once
    size_t  last_chars = std::string::npos;
    int32_t last_count = 0;
    const auto count = [&](size_t chars) -> int32_t {
        if (chars == 0) {
            return 0;
        }
        if (chars != last_chars) {
            last_chars = chars;
            last_count = count_raw(chars);
        }
        return last_count;
    };
    spans = common_chat_msg_spans();
    if (sc.has_system) {
        if (sc.has_head) {
            const int32_t head = count(sc.head);
            if (head >= chat_head_min() && sc.head < sc.full_size) {
                spans.lead_ends.push_back(head);
            }
        }
        for (const size_t c : sc.system_ends) {
            const int32_t at = count(c);
            if (spans.lead_ends.size() < 2 && (spans.lead_ends.empty() || spans.lead_ends.back() < at)) {
                spans.lead_ends.push_back(at);
            }
        }
        spans.preamble_end = count(sc.preamble);
    }
    if (sc.has_first) {
        spans.add(COMMON_CHAT_ROLE_USER, count(sc.first_user), 0);
    }
    if (sc.has_last) {
        spans.add(COMMON_CHAT_ROLE_USER, count(sc.last_user), 0);
    }
    spans_filled  = !spans.spans.empty();
    spans_pending = false;
}

void common_chat_session::finish_spans_default() const {
    const std::string full = prompt_parts.str();
    const llama_vocab * vocab = span_vocab;
    count_spans([&](size_t chars) {
        return (int32_t) common_tokenize(vocab, full.substr(0, chars), /*add_special*/ false, /*parse_special*/ true).size();
    });
}

void common_chat_session::finish_message_spans(const std::function<int32_t(size_t chars)> & count) {
    if (spans_pending) {
        count_spans(count);
    }
}

void common_chat_session::recount_message_spans(const std::function<int32_t(size_t chars)> & count) {
    if (span_vocab != nullptr) {
        count_spans(count);
    }
}

common_chat_session::common_chat_session(const common_chat_templates *        tmpls,
                                         const llama_vocab *                  vocab,
                                         const common_chat_templates_inputs & inputs,
                                         const common_chat_session_params &   params) {
    auto applied = common_chat_templates_apply(tmpls, inputs);

    templated    = true;
    prompt_parts = std::move(applied.prompt);

    // keep what a span needs to render one message in context, and take the user-turn starts from the template's
    // own render of them: the delimiters are only produced by the differential autoparser, and a specialized
    // handler gives none, which left first_user_message_pos()/last_user_message_pos() at -1 for those templates
    this->tmpls  = tmpls;
    this->inputs = inputs;

    if (vocab != nullptr && params.message_spans) {
        const std::string full = prompt_parts.str();
        const auto & msgs = inputs.messages;
        common_chat_span_chars & sc = span_chars;
        sc.full_size = full.size();

        // where message k begins in the prompt: the template's render of everything BEFORE it is a prefix of the
        // full render (both go through the same template in the same state), so its length is the boundary. A
        // render of message k itself is not usable: a template that treats its last message specially - the
        // newest turn carries fields the history turns had stripped - renders history differently, and matching
        // it put the first user turn at 180k in a 180k conversation. Each k is rendered once
        // the inputs with their long strings stubbed, and the full render read the same way
        common_chat_templates_inputs inputs_s;
        span_stub_view view;
        if (span_stub_on()) {
            std::unordered_map<std::string_view, std::string> stub_of;
            inputs_s = inputs;
            const auto stub_field = [&](std::string & dst, const std::string & real) {
                if (real.size() > SPAN_STUB_MIN) {
                    auto it = stub_of.find(real);
                    if (it == stub_of.end()) {
                        it = stub_of.emplace(std::string_view(real), span_stub(real)).first;
                    }
                    dst = it->second;
                }
            };
            for (size_t i = 0; i < msgs.size(); i++) {
                stub_field(inputs_s.messages[i].content, msgs[i].content);
                stub_field(inputs_s.messages[i].reasoning_content, msgs[i].reasoning_content);
                for (size_t j = 0; j < msgs[i].content_parts.size(); j++) {
                    stub_field(inputs_s.messages[i].content_parts[j].text, msgs[i].content_parts[j].text);
                }
            }
            size_t f = 0;
            for (const auto & part : prompt_parts.parts) {
                view.v_start.push_back(view.text.size());
                view.f_start.push_back(f);
                auto it = part.is_input() ? stub_of.find(part.text) : stub_of.end();
                if (it != stub_of.end()) {
                    view.text += it->second;
                    view.kind.push_back(2);
                } else {
                    view.text += part.text;
                    view.kind.push_back(part.is_input() ? 1 : 0);
                }
                f += part.text.size();
            }
            view.f_size = f;
            view.ok = !stub_of.empty();
        }

        // the common prefix of a render of `in` with the full one: from the stub view when it can say, else the real render
        const auto common_with_full = [&](const std::function<common_chat_templates_inputs()> & make_real,
                                          const common_chat_templates_inputs * in_stub) -> size_t {
            size_t got = std::string::npos;
            if (view.ok && in_stub != nullptr) {
                const std::string past_s = common_chat_templates_apply(tmpls, *in_stub).prompt.str();
                size_t c = 0;
                while (c < past_s.size() && c < view.text.size() && past_s[c] == view.text[c]) {
                    c++;
                }
                got = view.map(c);
                if (got != std::string::npos && !span_stub_verify()) {
                    return got;
                }
            }
            g_span_real_renders.fetch_add(1, std::memory_order_relaxed);
            const std::string past = common_chat_templates_apply(tmpls, make_real()).prompt.str();
            size_t chars = 0;
            while (chars < past.size() && chars < full.size() && past[chars] == full[chars]) {
                chars++;
            }
            if (got != std::string::npos && got != chars) {
                GGML_ABORT("message span: the stub render puts a turn at byte %zu, the real render at %zu", got, chars);
            }
            return chars;
        };

        std::vector<size_t> start_chars(msgs.size() + 1, std::string::npos);
        const auto turn_at = [&](size_t k) -> size_t {
            if (k == 0 || full.empty()) {
                return 0;
            }
            if (start_chars[k] != std::string::npos) {
                return start_chars[k];
            }
            const auto make_real = [&]() {
                common_chat_templates_inputs in = inputs;
                in.messages.assign(msgs.begin(), msgs.begin() + k);
                in.add_generation_prompt = false;
                return in;
            };
            common_chat_templates_inputs in_s;
            if (view.ok) {
                in_s = inputs_s;
                in_s.messages.resize(k);
                in_s.add_generation_prompt = false;
            }
            start_chars[k] = common_with_full(make_real, view.ok ? &in_s : nullptr);
            return start_chars[k];
        };

        // the end of the leading system/tools block: the preamble, and the depth that must not move. A resumed
        // tool conversation starts with system, then assistant/tool messages, and only then a user turn - pinning
        // "the first user turn" there puts the state 171k into the conversation and a new one every turn
        if (!msgs.empty() && msgs[0].role == "system") {
            sc.has_system = true;
            // [head] what the template renders before the first message's text - a reasoning-effort line, the
            // tools block - is shared by every conversation with the same tools, whatever its system prompt says.
            // Its end is where the first message's text starts: the common prefix with a render that changes only
            // that text. A short head prefills faster than its state is copied out and back
            try {
                const std::string probe = msgs[0].content == "\x01" ? "\x02" : "\x01";
                const auto make_real = [&]() {
                    common_chat_templates_inputs in = inputs;
                    in.messages[0].content = probe;
                    in.messages[0].content_parts.clear();
                    return in;
                };
                common_chat_templates_inputs in_s;
                if (view.ok) {
                    in_s = inputs_s;
                    in_s.messages[0].content = probe;
                    in_s.messages[0].content_parts.clear();
                }
                sc.head     = common_with_full(make_real, view.ok ? &in_s : nullptr);
                sc.has_head = true;
            } catch (const std::exception &) {
                // a template that rejects the probe has no head boundary to offer
            }

            size_t k = 0;
            // only the system messages are preamble: a leading assistant turn is history, not the head a client
            // re-sends unchanged, and pinning its end put a second, meaningless pin in every conversation
            while (k < msgs.size() && msgs[k].role == "system") {
                sc.system_ends.push_back(turn_at(k + 1));
                k++;
            }
            sc.preamble = turn_at(k);
        }

        for (size_t k = 0; k < msgs.size(); k++) {
            if (msgs[k].role == "user") {
                sc.has_first  = true;
                sc.first_user = turn_at(k);
                break;
            }
        }
        for (size_t k = msgs.size(); k-- > 0; ) {
            if (msgs[k].role == "user") {
                sc.has_last  = true;
                sc.last_user = turn_at(k);
                break;
            }
        }
        span_vocab    = vocab;
        spans_pending = true;
        if (!params.message_spans_deferred) {
            finish_spans_default();
        }
    }
    result.role  = "assistant";

    grammar_text           = std::move(applied.grammar);
    grammar_lazy           = applied.grammar_lazy;
    stops                  = std::move(applied.additional_stops);
    generation_prompt_text = applied.generation_prompt;
    thinking_start         = std::move(applied.thinking_start_tag);
    thinking_ends          = std::move(applied.thinking_end_tags);
    media_marker_text      = params.media_marker;

    parser_params.format            = applied.format;
    parser_params.debug             = params.debug;
    parser_params.parser            = std::move(applied.parser);

    if (vocab) {
        parser_params.generation_prompt = common_chat_input_tokenize(vocab, applied.generation_prompt);
    } else if (params.tokenize) {
        parser_params.generation_prompt = params.tokenize(applied.generation_prompt);
    } else {
        parser_params.generation_prompt = common_chat_input(applied.generation_prompt);
    }

    delimiters = std::move(applied.message_delimiters);

    if (vocab) {
        common_params_sampling resolved;
        resolved.grammar_lazy = applied.grammar_lazy;
        common_sampling_add_preserved_tokens(resolved, vocab, applied.preserved_tokens);
        common_sampling_add_grammar_triggers(resolved, vocab, std::move(applied.grammar_triggers));
        preserved_tokens = std::move(resolved.preserved_tokens);
        grammar_triggers = std::move(resolved.grammar_triggers);

        delimiters.tokenize(vocab);
    } else {
        grammar_triggers = std::move(applied.grammar_triggers);
    }

    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && !params.echo) {
        // start from the prefill so it is not emitted as part of the first delta
        result = common_chat_parse(input, true, parser_params);
    }
}

void common_chat_session::apply_sampling(common_params_sampling & sampling) const {
    if (!templated) {
        return;
    }
    if (!grammar_text.empty()) {
        sampling.grammar = {COMMON_GRAMMAR_TYPE_TOOL_CALLS, grammar_text};
    } else if (sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT) {
        // drop the schema grammar when the template does not use it, since it would reject the generation prompt
        sampling.grammar = {};
    }
    sampling.grammar_lazy      = grammar_lazy;
    sampling.generation_prompt = generation_prompt_text;
    sampling.preserved_tokens.insert(preserved_tokens.begin(), preserved_tokens.end());
    sampling.grammar_triggers.insert(sampling.grammar_triggers.end(), grammar_triggers.begin(), grammar_triggers.end());
}

const common_chat_msg & common_chat_session::feed(const common_chat_input & chunk) {
    GGML_ASSERT(!finished && "feed() after finish()");
    if (common_chat_parser_mode() != 0 && !parser_params.debug) {
        return feed_vm(chunk, true);
    }
    input.append(chunk);
    auto msg = common_chat_parse(input, true, parser_params);
    if (!msg.empty()) {
        result = std::move(msg);
    }
    return result;
}

const common_chat_msg & common_chat_session::finish(const common_chat_input & chunk) {
    GGML_ASSERT(!finished && "finish() called twice");
    finished = true;
    if (common_chat_parser_mode() != 0 && !parser_params.debug) {
        return feed_vm(chunk, false);
    }
    input.append(chunk);
    auto msg = common_chat_parse(input, false, parser_params);
    if (!msg.empty()) {
        result = std::move(msg);
    }
    return result;
}

//
// allocation-free output parser
//

static size_t chat_vm_msg_bytes(const common_chat_msg & msg) {
    size_t n = msg.role.capacity() + msg.content.capacity() + msg.reasoning_content.capacity() +
               msg.tool_name.capacity() + msg.tool_call_id.capacity() + msg.extra_json.capacity() +
               msg.content_parts.capacity() * sizeof(common_chat_msg_content_part) +
               msg.tool_calls.capacity() * sizeof(common_chat_tool_call);
    for (const auto & p : msg.content_parts) {
        n += p.type.capacity() + p.text.capacity() + p.name.capacity();
    }
    for (const auto & c : msg.tool_calls) {
        n += c.name.capacity() + c.arguments.capacity() + c.id.capacity();
    }
    return n;
}

static void chat_vm_msg_release(common_chat_msg & msg) {
    std::string().swap(msg.role);
    std::string().swap(msg.content);
    std::string().swap(msg.reasoning_content);
    std::string().swap(msg.tool_name);
    std::string().swap(msg.tool_call_id);
    std::string().swap(msg.extra_json);
    for (auto & p : msg.content_parts) {
        std::string().swap(p.type);
        std::string().swap(p.text);
        std::string().swap(p.name);
    }
    std::vector<common_chat_msg_content_part>().swap(msg.content_parts);
    for (auto & c : msg.tool_calls) {
        std::string().swap(c.name);
        std::string().swap(c.arguments);
        std::string().swap(c.id);
    }
    std::vector<common_chat_tool_call>().swap(msg.tool_calls);
}

struct common_chat_vm_state {
    common_peg_vm             vm;
    common_chat_peg_vm_mapper mapper;
    common_chat_msg           scratch;
    common_chat_msg           spare; // the buffers the session's result had, while it uses the pooled ones
    common_peg_vm_result      last;
    bool                      started = false;

    common_chat_vm_state() { mapper.reserve(16); }

    // buffer bytes this state keeps across sessions, and their release when the pool will not hold them
    size_t bytes() const;
    void   release();
};

size_t common_chat_vm_state::bytes() const {
    return sizeof(*this) + vm.bytes() + mapper.bytes() + chat_vm_msg_bytes(scratch) + chat_vm_msg_bytes(spare);
}

void common_chat_vm_state::release() {
    vm.release();
    mapper.release();
    chat_vm_msg_release(scratch);
    chat_vm_msg_release(spare);
    last    = {};
    started = false;
}

// the pool keeps at most this many states and this many bytes of their buffers, and shrinks a returning state whose
// buffers grew past its share back to the state object itself
static constexpr size_t k_chat_vm_pool_max_states = 64;
static constexpr size_t k_chat_vm_pool_max_bytes  = 8 * 1024 * 1024;
static constexpr size_t k_chat_vm_state_max_bytes = 1 * 1024 * 1024;

static std::mutex                           g_chat_vm_pool_mutex;
static std::vector<common_chat_vm_state *> g_chat_vm_pool;

static common_chat_vm_state * chat_vm_pool_get() {
    {
        std::lock_guard<std::mutex> lock(g_chat_vm_pool_mutex);
        if (!g_chat_vm_pool.empty()) {
            auto * st = g_chat_vm_pool.back();
            g_chat_vm_pool.pop_back();
            return st;
        }
    }
    return new common_chat_vm_state();
}

static void chat_vm_pool_put(common_chat_vm_state * st) {
    if (st == nullptr) {
        return;
    }
    st->started = false;
    st->vm.invalidate();
    if (st->bytes() > k_chat_vm_state_max_bytes) {
        st->release();
    }
    std::lock_guard<std::mutex> lock(g_chat_vm_pool_mutex);
    if (g_chat_vm_pool.size() >= k_chat_vm_pool_max_states) {
        delete st;
        return;
    }
    size_t used = st->bytes();
    for (const auto * p : g_chat_vm_pool) {
        used += p->bytes();
    }
    if (used > k_chat_vm_pool_max_bytes) {
        delete st;
        return;
    }
    g_chat_vm_pool.push_back(st);
}

common_chat_vm_pool_stats common_chat_vm_pool_stats_get() {
    std::lock_guard<std::mutex> lock(g_chat_vm_pool_mutex);
    common_chat_vm_pool_stats s;
    s.states          = g_chat_vm_pool.size();
    s.max_states      = k_chat_vm_pool_max_states;
    s.max_bytes       = k_chat_vm_pool_max_bytes;
    s.max_state_bytes = k_chat_vm_state_max_bytes;
    for (const auto * p : g_chat_vm_pool) {
        s.bytes += p->bytes();
    }
    return s;
}

common_chat_vm_handle::common_chat_vm_handle(const common_chat_vm_handle & other) {
    if (other.p != nullptr) {
        p  = chat_vm_pool_get();
        *p = *other.p;
    }
}

common_chat_vm_handle & common_chat_vm_handle::operator=(const common_chat_vm_handle & other) {
    if (this != &other) {
        if (other.p == nullptr) {
            chat_vm_pool_put(p);
            p = nullptr;
        } else {
            if (p == nullptr) {
                p = chat_vm_pool_get();
            }
            *p = *other.p;
        }
    }
    return *this;
}

common_chat_vm_handle & common_chat_vm_handle::operator=(common_chat_vm_handle && other) noexcept {
    if (this != &other) {
        chat_vm_pool_put(p);
        p       = other.p;
        other.p = nullptr;
    }
    return *this;
}

common_chat_vm_handle::~common_chat_vm_handle() {
    chat_vm_pool_put(p);
}

common_chat_vm_state & common_chat_vm_handle::acquire() {
    if (p == nullptr) {
        p = chat_vm_pool_get();
    }
    return *p;
}

static int  g_chat_parser_mode   = -1;
static bool g_chat_parser_verify = false;

int common_chat_parser_mode() {
    if (g_chat_parser_mode < 0) {
        const char * m = getenv("LLAMA_CHAT_PARSER");
        const char * v = getenv("LLAMA_CHAT_PARSER_VERIFY");
        g_chat_parser_mode   = m ? std::max(0, std::min(2, atoi(m))) : 2;
        g_chat_parser_verify = v && atoi(v) != 0;
    }
    return g_chat_parser_mode;
}

void common_chat_parser_set_mode(int mode, bool verify) {
    g_chat_parser_mode   = mode;
    g_chat_parser_verify = verify;
}

static thread_local common_chat_parser_stats g_chat_parser_stats;

const common_chat_parser_stats & common_chat_parser_last_stats() {
    return g_chat_parser_stats;
}

// per format: calls compared, and of them the final ones
struct chat_vm_verify_counts {
    std::mutex                                           mutex;
    std::map<std::string, std::pair<size_t, size_t>>     by_format;
    std::set<size_t>                                     grammars;
    ~chat_vm_verify_counts() {
        if (by_format.empty()) {
            return;
        }
        size_t total = 0;
        for (const auto & [name, n] : by_format) {
            total += n.first;
        }
        fprintf(stderr, "LLAMA_CHAT_PARSER_VERIFY: %zu calls identical, %zu distinct grammars, %zu formats\n", total,
                grammars.size(), by_format.size());
        for (const auto & [name, n] : by_format) {
            fprintf(stderr, "  %-40s %8zu calls %6zu final\n", name.c_str(), n.first, n.second);
        }
    }
};
static chat_vm_verify_counts g_chat_vm_verify_counts;

static void chat_vm_dump(const common_peg_arena & arena, const common_chat_vm_state & st, common_peg_parse_flags flags) {
    common_peg_ast_arena    ast;
    common_peg_parse_result pr;
    st.vm.to_ast(arena, st.last, ast, pr);
    fprintf(stderr, "--- vm result %s %zu..%zu, resumed at %zu\n%s\n", common_peg_parse_result_type_name(st.last.type),
            st.last.start, st.last.end, st.vm.last_resume_pos, ast.dump().c_str());
    std::vector<llama_token> vm_tokens;
    st.vm.tokens.to_dense(vm_tokens);
    common_peg_parse_context ctx(st.vm.text, std::move(vm_tokens), flags);
    auto r = arena.parse(ctx);
    fprintf(stderr, "--- recursive result %s %zu..%zu, top nodes:", common_peg_parse_result_type_name(r.type), r.start, r.end);
    for (auto id : r.nodes) {
        fprintf(stderr, " %zu", id);
    }
    fprintf(stderr, "\n%s\n", ctx.ast.dump().c_str());
    fprintf(stderr, "--- vm top nodes:");
    for (auto id : pr.nodes) {
        fprintf(stderr, " %zu", id);
    }
    fprintf(stderr, "\n");
}

static void chat_vm_compare(const common_chat_msg & a, const std::string & a_err, const common_chat_msg & b,
                            const std::string & b_err, const std::string & text, bool is_partial,
                            const common_peg_arena & arena, const common_chat_vm_state & st, common_peg_parse_flags flags) {
    auto fail = [&](const char * what) {
        chat_vm_dump(arena, st, flags);
        fprintf(stderr, "LLAMA_CHAT_PARSER_VERIFY: %s differs (%s, %zu bytes)\n--- input\n%s\n", what,
                is_partial ? "partial" : "final", text.size(), text.c_str());
        fprintf(stderr, "--- recursive: error '%s'\ncontent '%s'\nreasoning '%s'\n", a_err.c_str(), a.content.c_str(),
                a.reasoning_content.c_str());
        for (const auto & tc : a.tool_calls) {
            fprintf(stderr, "tool '%s' id '%s' args '%s'\n", tc.name.c_str(), tc.id.c_str(), tc.arguments.c_str());
        }
        fprintf(stderr, "--- vm: error '%s'\ncontent '%s'\nreasoning '%s'\n", b_err.c_str(), b.content.c_str(),
                b.reasoning_content.c_str());
        for (const auto & tc : b.tool_calls) {
            fprintf(stderr, "tool '%s' id '%s' args '%s'\n", tc.name.c_str(), tc.id.c_str(), tc.arguments.c_str());
        }
        fflush(stderr);
        abort();
    };
    if (a_err != b_err) {
        fail("error");
    }
    if (!a_err.empty()) {
        return;
    }
    if (a.role != b.role) {
        fail("role");
    }
    if (a.content != b.content) {
        fail("content");
    }
    if (a.reasoning_content != b.reasoning_content) {
        fail("reasoning_content");
    }
    if (a.tool_calls.size() != b.tool_calls.size()) {
        fail("tool call count");
    }
    for (size_t i = 0; i < a.tool_calls.size(); i++) {
        if (!(a.tool_calls[i] == b.tool_calls[i])) {
            fail("tool call");
        }
    }
    if (a.content_parts.size() != b.content_parts.size() || a.tool_name != b.tool_name ||
        a.tool_call_id != b.tool_call_id || a.extra_json != b.extra_json) {
        fail("other fields");
    }
}

common_chat_session::~common_chat_session() {
    if (auto * st = vm.get(); st != nullptr && st->started) {
        std::swap(st->spare, result);
    }
}

const common_chat_msg & common_chat_session::feed_vm(const common_chat_input & chunk, bool is_partial) {
    auto &                   st     = vm.acquire();
    const common_peg_arena & arena  = parser_params.parser.empty() ? chat_content_only_parser() : parser_params.parser;
    const int                mode   = common_chat_parser_mode();

    if (!st.started) {
        st.vm.bind(arena);
        st.mapper.forget_arena();
        if (g_chat_parser_verify) {
            const size_t h = std::hash<std::string>{}(arena.dump(arena.root()));
            std::lock_guard<std::mutex> lock(g_chat_vm_verify_counts.mutex);
            g_chat_vm_verify_counts.grammars.insert(h);
        }
        // the result takes pooled buffers too, they come back in the destructor
        st.mapper.assign_msg(st.spare, result);
        std::swap(st.spare, result);
        st.vm.reset_input();
        st.vm.append(parser_params.generation_prompt.text, parser_params.generation_prompt.tokens);
        st.vm.append(input.text, input.tokens);
        st.started = true;
    } else if (!st.vm.bound_to(arena)) {
        // a copied or moved session: the same grammar in another arena object
        st.vm.rebind(arena);
    }
    st.vm.append(chunk.text, chunk.tokens);

    if (parser_params.parser.empty()) {
        LOG_DBG("No parser definition detected, assuming pure content parser.\n");
    }

    common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_LENIENT;
    if (!is_partial) {
        flags |= COMMON_PEG_PARSE_FLAG_COMPLETE;
    }

    std::string err;
    bool        use = false; // the parse gave a message to take
    try {
        const auto t0  = ggml_time_us();
        const auto res = st.vm.run(arena, flags, mode >= 2);
        const auto t1  = ggml_time_us();
        st.last        = res;
        g_chat_parser_stats.parse_us = (double) (t1 - t0);

        g_chat_parser_stats.input_bytes = st.vm.text.size();
        g_chat_parser_stats.resume_pos  = st.vm.last_resume_pos;
        g_chat_parser_stats.steps       = st.vm.last_steps;
        g_chat_parser_stats.nodes       = st.vm.nodes.size();

        if (res.fail()) {
            if (!(is_partial && res.end > 0)) {
                // the recursive parser's log lines, word for word
                LOG_WRN("%s: unparsed %s output: %s\n", "common_chat_peg_parse",
                        common_chat_format_name(parser_params.format), st.vm.text.substr(res.end).c_str());
                LOG_DBG("%s: full %s output triggering error:\n=== BEGIN ===\n%s\n=== END ===\n",
                        "common_chat_peg_parse", common_chat_format_name(parser_params.format), st.vm.text.c_str());
                throw std::runtime_error(std::string("The model produced output that does not match the expected ") +
                                         common_chat_format_name(parser_params.format) + " format");
            }
            // what the mapper makes of a failed result, which has no nodes
            st.scratch.role = "assistant";
            st.scratch.content.clear();
            st.scratch.content_parts.clear();
            st.scratch.reasoning_content.clear();
            st.mapper.assign_msg(st.scratch, common_chat_msg());
            st.scratch.role = "assistant";
            st.scratch.tool_name.clear();
            st.scratch.tool_call_id.clear();
            st.scratch.extra_json.clear();
        } else if (parser_params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4 ||
                   parser_params.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
            // these mappers read the AST by id, they get the one the recursive parser builds
            common_peg_ast_arena    ast;
            common_peg_parse_result pr;
            st.vm.to_ast(arena, res, ast, pr);
            common_chat_msg msg;
            msg.role = "assistant";
            if (parser_params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
                common_chat_peg_gemma4_mapper(msg).from_ast(ast, pr);
            } else {
                common_chat_peg_minimax_m3_mapper(msg).from_ast(ast, pr);
            }
            st.scratch = std::move(msg);
        } else {
            st.mapper.map(arena, st.vm, res, st.scratch);
        }
        g_chat_parser_stats.map_us = (double) (ggml_time_us() - t1);
        use = true;
    } catch (const std::exception & e) {
        if (!g_chat_parser_verify) {
            throw;
        }
        err = e.what();
    }

    if (g_chat_parser_verify) {
        const size_t gp = parser_params.generation_prompt.size();
        common_chat_input old_in;
        old_in.text.assign(st.vm.text, gp, std::string::npos);
        st.vm.tokens.to_dense(old_in.tokens, gp);
        common_chat_msg old_msg;
        std::string     old_err;
        try {
            old_msg = common_chat_parse(old_in, is_partial, parser_params);
        } catch (const std::exception & e) {
            old_err = e.what();
        }
        static const common_chat_msg none;
        chat_vm_compare(old_msg, old_err, err.empty() ? st.scratch : none, err, st.vm.text, is_partial, arena, st, flags);
        {
            std::lock_guard<std::mutex> lock(g_chat_vm_verify_counts.mutex);
            auto & n = g_chat_vm_verify_counts.by_format[common_chat_format_name(parser_params.format)];
            n.first++;
            n.second += !is_partial;
        }
        if (!err.empty()) {
            throw std::runtime_error(err);
        }
    }

    if (use && !st.scratch.empty()) {
        std::swap(result, st.scratch);
    }
    return result;
}

common_json common_chat_templates_get_caps(const common_chat_templates * chat_templates) {
    GGML_ASSERT(chat_templates != nullptr);
    GGML_ASSERT(chat_templates->template_default != nullptr);
    // take the more expressive template when available
    const auto & caps = chat_templates->template_tool_use != nullptr ? chat_templates->template_tool_use->caps
                                                                      : chat_templates->template_default->caps;
    common_json result = caps.to_map();
    result["reasoning_effort_levels"] = caps.reasoning_effort_levels;
    result["reasoning_effort_rejected"] = caps.reasoning_effort_rejected;
    return result;
}

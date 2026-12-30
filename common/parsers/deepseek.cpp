#include "parsers.h"
#include "log.h"

// The DeepSeek V4 reference implementation renders consecutive tool results into a single
// user block, ordered by the tool call order of the preceding assistant message (matched
// by tool call id) rather than by the order they appear in the conversation.
static json deepseek_v4_sort_tool_results(const json & messages) {
    json adjusted = messages;
    std::map<std::string, size_t> call_order;

    for (size_t i = 0; i < adjusted.size();) {
        const auto & msg  = adjusted[i];
        const auto   role = msg.value("role", "");

        if (role == "assistant" && msg.contains("tool_calls") &&
                msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty()) {
            call_order.clear();
            const auto & tool_calls = msg.at("tool_calls");
            for (size_t idx = 0; idx < tool_calls.size(); idx++) {
                auto id = tool_calls[idx].value("id", "");
                if (!id.empty()) {
                    call_order[id] = idx;
                }
            }
            i++;
            continue;
        }

        if (role != "user" && role != "tool") {
            i++;
            continue;
        }

        // collect a maximal run of user/tool messages - they render into one user block
        std::vector<size_t> tool_positions;
        size_t run_end = i;
        for (; run_end < adjusted.size(); run_end++) {
            const auto r = adjusted[run_end].value("role", "");
            if (r == "tool") {
                tool_positions.push_back(run_end);
            } else if (r != "user") {
                break;
            }
        }

        if (tool_positions.size() > 1 && !call_order.empty()) {
            std::vector<json> results;
            results.reserve(tool_positions.size());
            for (auto pos : tool_positions) {
                results.push_back(adjusted[pos]);
            }
            std::stable_sort(results.begin(), results.end(), [&](const json & a, const json & b) {
                const auto order = [&](const json & m) {
                    auto it = call_order.find(m.value("tool_call_id", ""));
                    return it == call_order.end() ? (size_t) 0 : it->second;
                };
                return order(a) < order(b);
            });
            for (size_t k = 0; k < tool_positions.size(); k++) {
                adjusted[tool_positions[k]] = std::move(results[k]);
            }
        }

        i = run_end;
    }

    return adjusted;
}

namespace {

struct deepseek_dialect final : common_chat_dialect {
    // V4 uses the same DSML markup as V3.2, but names the tool call block "tool_calls"
    // instead of "function_calls", renders tool results in tool call order and its
    // non-thinking generation prompt ends with a bare </think> instead of an empty
    // <think></think> pair.
    bool is_v4;
    // V4.1: DSML tag names carry a leading space, e.g. <｜DSML｜ calls>
    bool is_v41;
    // the template renders a latest_reminder message (V4.1 GGUFs)
    bool has_reminder;

    explicit deepseek_dialect(const std::string & src)
        : is_v4(src.find("function_calls") == std::string::npos)
        , is_v41(is_v4 && src.find("｜DSML｜ calls>") != std::string::npos)
        , has_reminder(is_v41 && src.find("latest_reminder") != std::string::npos) {}

    const char * name() const override { return "DeepSeek V3.2/V4/V4.1"; }

    common_chat_params init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_params deepseek_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_params data;

    std::optional<json> adjusted_messages;
    if (is_v4) {
        adjusted_messages = deepseek_v4_sort_tool_results(inputs.messages);
    }

    // V4.1 can declare tools on a system message instead of top-level "tools": parse calls to those too.
    json tools = inputs.tools;
    if (is_v41 && !(tools.is_array() && !tools.empty()) && inputs.messages.is_array()) {
        for (const auto & msg : inputs.messages) {
            if (msg.value("role", "") == "system" && msg.contains("tools") && msg.at("tools").is_array()) {
                if (!tools.is_array()) {
                    tools = json::array();
                }
                for (const auto & tool : msg.at("tools")) {
                    tools.push_back(tool);
                }
            }
        }
    }

    auto has_tools           = tools.is_array() && !tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    std::optional<json> additional_context;
    if (is_v4 && has_response_format) {
        additional_context = json{ { "response_format", inputs.json_schema } };
    }
    // V4.1 raises on anything but low/high/max or 1-100: map minimal -> low, xhigh -> max, medium -> default
    if (is_v41 && inputs.extra_context.is_object() && inputs.extra_context.contains("reasoning_effort") &&
        inputs.extra_context.at("reasoning_effort").is_string()) {
        const std::string effort = inputs.extra_context.at("reasoning_effort").get<std::string>();
        json mapped;
        if (effort == "minimal") {
            mapped = "low";
        } else if (effort == "xhigh") {
            mapped = "max";
        } else if (effort == "medium") {
            mapped = nullptr;
        }
        if (effort == "minimal" || effort == "xhigh" || effort == "medium") {
            LOG_DBG("%s: DeepSeek V4.1 reasoning_effort '%s' -> %s\n", __func__, effort.c_str(),
                    mapped.is_null() ? "unset (template default)" : mapped.get<std::string>().c_str());
            if (!additional_context.has_value()) {
                additional_context = json::object();
            }
            (*additional_context)["reasoning_effort"] = mapped;
        }
    }

    const std::string DSML         = "｜DSML｜";
    const std::string THINK_START  = "<think>";
    const std::string THINK_END    = "</think>";
    const std::string TAG_SP       = is_v41 ? " " : "";
    const std::string TC_BLOCK     = is_v41 ? "calls" : is_v4 ? "tool_calls" : "function_calls";
    const std::string FC_START     = "<" + DSML + TAG_SP + TC_BLOCK + ">";
    const std::string FC_END       = "</" + DSML + TAG_SP + TC_BLOCK + ">";
    const std::string INVOKE_START = "<" + DSML + TAG_SP + "invoke";
    const std::string INVOKE_END   = "</" + DSML + TAG_SP + "invoke>";
    const std::string PARAM_START  = "<" + DSML + TAG_SP + "parameter";
    const std::string PARAM_END    = "</" + DSML + TAG_SP + "parameter>";
    const std::string GEN_PROMPT   = "<｜Assistant｜>";
    const std::string TC_SEPARATOR = "\n\n";

    // lets the server find user turns in the prompt and place context checkpoints there
    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, GEN_PROMPT },
        { COMMON_CHAT_ROLE_USER, "<｜User｜>" },
    };

    // tool_choice=none keeps the tools in the prompt, so the model still reaches for them. A latest_reminder after
    // the last message says calls are off. It renders after every kept prefix, and the parser never sees it
    std::optional<json> prompt_messages = adjusted_messages;
    if (inputs.tool_none_reminder && has_reminder && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE &&
        tools.is_array() && !tools.empty() && inputs.add_generation_prompt && !inputs.has_continuation()) {
        json msgs = adjusted_messages.has_value() ? *adjusted_messages : inputs.messages;
        msgs.push_back({
            { "role", "latest_reminder" },
            { "content", "Tool calls are disabled for this reply. Do not call any tool; answer in plain text." },
        });
        prompt_messages = std::move(msgs);
    }

    data.prompt = common_chat_template_direct_apply_impl(
        tmpl, inputs, prompt_messages, std::nullopt, additional_context);
    data.generation_prompt = common_chat_template_generation_prompt_impl(
        tmpl, inputs, adjusted_messages, std::nullopt, additional_context);
    data.format             = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking  = true;
    data.thinking_start_tag = THINK_START;
    data.thinking_end_tags  = {THINK_END, FC_START};
    data.preserved_tokens   = {
        DSML,
        THINK_START,
        THINK_END,
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        if (is_v4 && msg.reasoning_content.empty()) {
            data.generation_prompt = GEN_PROMPT + THINK_END;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += msg.render_content();
            }
        } else {
            data.generation_prompt = GEN_PROMPT + THINK_START + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += THINK_END + msg.render_content();
            }
        }

        data.prompt.append(data.generation_prompt);
    }

    bool require_tools   = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    bool has_tool_calls = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;

    data.parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(GEN_PROMPT);
        auto end               = p.end();

        // build tool call section first since we might need it in reasoning
        auto tool_choice = p.choice();
        if (has_tool_calls) {
            // A string value may hold balanced DSML markup (a file about DSML), closers included.
            // Markup is held back from a stream until the value's own closer is known; a value
            // that does not balance falls back to the first closer.
            const std::string DSML_OPEN  = "<" + DSML;
            const std::string DSML_CLOSE = "</" + DSML;
            auto attr       = p.chars("[^\"<>\\n]", 0, -1);
            auto any_flag   = p.literal("\" string=\"true\">") | p.literal("\" string=\"false\">") | p.literal("\">");
            auto text       = p.until_one_of({ DSML_OPEN, DSML_CLOSE });
            auto nested_ref = p.ref("dsml-nested-value");
            auto nested_elem = p.choice({
                p.literal(PARAM_START + " name=\"") + attr + any_flag + nested_ref + p.literal(PARAM_END),
                p.literal(INVOKE_START + " name=\"") + attr + p.literal("\">") + nested_ref + p.literal(INVOKE_END),
                p.literal(FC_START) + nested_ref + p.literal(FC_END),
                p.literal(DSML_OPEN),
            });
            auto markup       = p.zero_or_more(nested_elem + text);
            p.rule("dsml-nested-value", text + markup);
            auto value_close  = p.literal(PARAM_END) + p.peek(p.space() + (p.literal(PARAM_START) | p.literal(INVOKE_END)));
            auto string_value = p.rule("dsml-string-value",
                (p.tool_arg_string_value(text + p.peek(markup + value_close) + markup) + p.tool_arg_close(p.literal(PARAM_END))) |
                (p.tool_arg_string_value(p.until(PARAM_END)) + p.tool_arg_close(p.literal(PARAM_END))));

            foreach_function(tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                std::vector<common_peg_parser> required_parsers;
                std::vector<common_peg_parser> optional_parsers;
                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                    bool is_string = param.schema->may_be_string();

                    // a missing string= attribute reads the value by the schema's type
                    auto json_value = p.tool_arg_json_value(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema",
                                                                     doc, *param.schema)) +
                                      p.tool_arg_close(p.literal(PARAM_END));
                    auto open = [&](const std::string & flag) {
                        return p.tool_arg_open(p.literal(PARAM_START + " name=\"") + p.tool_arg_name(p.literal(param.name)) +
                                               p.literal(flag));
                    };
                    // string="false" text that is not JSON is taken as a string (V4.1 writes 256M there). The
                    // grammar keeps only the forms it allowed before, so the fallback is parse-only. A JSON value
                    // that may still turn into text streams whole, or "256" would go out before "256M"
                    const std::string arg_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);
                    auto typed_text = open("\" string=\"false\">") + string_value;
                    common_peg_parser arg_body = p.eps();
                    if (is_string) {
                        auto strict = p.rule(arg_name + "-text", (open("\" string=\"true\">") | open("\">")) + string_value);
                        arg_body = p.gbnf(strict | (open("\" string=\"false\">") + p.atomic(json_value)) | typed_text, arg_name + "-text");
                    } else {
                        auto strict = p.rule(arg_name + "-typed", open("\" string=\"false\">") + p.atomic(json_value));
                        arg_body = p.gbnf(strict | typed_text, arg_name + "-typed") | (open("\">") + (p.atomic(json_value) | string_value));
                    }
                    auto arg = p.tool_arg(arg_body);

                    auto named_arg = p.rule("tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index), arg);
                    if (param.required) {
                        required_parsers.push_back(named_arg);
                    } else {
                        optional_parsers.push_back(named_arg);
                    }
                });

                common_peg_parser args_seq = p.eps();
                for (size_t i = 0; i < required_parsers.size(); i++) {
                    if (i > 0) {
                        args_seq = args_seq + p.space();
                    }
                    args_seq = args_seq + required_parsers[i];
                }

                if (!optional_parsers.empty()) {
                    common_peg_parser any_opt = p.choice();
                    for (const auto & opt : optional_parsers) {
                        any_opt |= opt;
                    }
                    args_seq = args_seq + p.repeat(p.space() + any_opt, 0, -1);
                }

                common_peg_parser invoke_body = args_seq;
                auto              func_parser = p.tool(p.tool_open(p.literal(INVOKE_START + " name=\"") +
                                                                   p.tool_name(p.literal(name)) + p.literal("\">\n")) +
                                                       invoke_body + p.space() + p.tool_close(p.literal(INVOKE_END)));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), func_parser);
            });
        }

        common_peg_parser tool_calls = p.eps();
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice +
                p.zero_or_more(p.space() + tool_choice) + p.space() + p.literal(FC_END));
        } else {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice + p.space() + p.literal(FC_END));
        }

        auto reasoning = p.eps();
        auto reasoning_with_tc = p.eps();
        auto obligatory_tool_calls = tool_calls;
        bool allow_reasoning_with_tc = false;

        if (!require_tools) {
            tool_calls = p.optional(tool_calls);
        }

        if (extract_reasoning && inputs.enable_thinking) {
            // V4.1 renders a continuation without reasoning as "<｜Assistant｜></think>" even in thinking mode,
            // so consume the bare THINK_END too or it leaks into the content
            reasoning = is_v41 ? p.optional((THINK_START + p.reasoning(p.until(THINK_END)) + THINK_END) | p.literal(THINK_END))
                               : p.optional(THINK_START + p.reasoning(p.until(THINK_END)) + THINK_END);
            reasoning_with_tc = THINK_START +
                p.reasoning(p.until_one_of({ TC_SEPARATOR + FC_START, FC_START, THINK_END })) +
                p.space() + obligatory_tool_calls;
            allow_reasoning_with_tc = true;
        } else if (extract_reasoning) {
            // Thinking disabled but reasoning extraction requested: the generation prompt
            // contains an empty <think></think> pair (V3.2) or a bare </think> (V4) that
            // must still be consumed.
            reasoning = is_v4
                ? p.optional(p.literal(THINK_END))
                : p.optional(p.literal(THINK_START) + p.until(THINK_END) + p.literal(THINK_END));
        }

        if (has_response_format) {
            auto response_format = p.rule("response-format",
                p.literal("```json") + p.space() +
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)) +
                p.space() + p.literal("```"));
            return generation_prompt + reasoning + response_format + end;
        }

        if (!has_tool_calls && has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE && inputs.tool_none_strip) {
            // the tools stay in the prompt for its cache, so a call block can still come: drop it, whole or cut
            auto prose      = p.content(p.until_one_of({ TC_SEPARATOR + FC_START, FC_START }));
            auto suppressed = p.optional(p.literal(TC_SEPARATOR)) + p.literal(FC_START) + p.until(FC_END) +
                              p.optional(p.literal(FC_END));
            return generation_prompt + reasoning + prose + p.zero_or_more(suppressed + prose) + end;
        }

        if (!has_tool_calls) {
            return generation_prompt + reasoning + p.content(p.rest()) + end;
        }

        auto content_before_tools = p.negate(p.literal(THINK_START)) +
            p.content(p.until_one_of({ TC_SEPARATOR + FC_START, FC_START })) +
            p.space();
        return allow_reasoning_with_tc ? generation_prompt + (reasoning_with_tc | (reasoning + content_before_tools + tool_calls)) + end :
            generation_prompt + reasoning + content_before_tools + tool_calls + end;
    });

    if (include_grammar) {
        data.grammar_lazy = !has_response_format && has_tools && !require_tools;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, data.grammar_lazy);
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, FC_START },
        };
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_deepseek_v3_2(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // DeepSeek V3.2/V4 format detection: template defines dsml_token and uses it for tool calls.
    // The template source contains the token as a variable assignment, not as a literal in markup.
    // V3.2 names the tool call block "function_calls", V4 names it "tool_calls".
    // V4.1 tag names have a leading space and its template does not name the dsml_token variable.
    if ((src.find("dsml_token") != std::string::npos &&
         src.find("DSML") != std::string::npos &&
         (src.find("function_calls") != std::string::npos ||
          src.find("tool_calls") != std::string::npos)) ||
        src.find("｜DSML｜ calls>") != std::string::npos) {
        return std::make_unique<deepseek_dialect>(src);
    }
    return nullptr;
}

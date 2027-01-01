#include "server-task.h"

#include <algorithm>
#include <cstring>

#include "build-info.h"
#include "json-writer.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"

#include <cmath>
#include <mutex>
#include <sstream>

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
            {"chat_format",               common_chat_format_name(chat_format)},
            {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
            {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
            {"generation_prompt",         sampling.generation_prompt},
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
        {"chat_format",               common_chat_format_name(chat_format)},
        {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
        {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
        {"generation_prompt",         sampling.generation_prompt},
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
// [chat-delta] on unless LLAMA_SERVER_CHAT_DELTA=0: the per-token update compares and copies only what the message gained,
// and the message buffers come from a pool, so a stream allocates nothing once a message as long has been served.
// LLAMA_SERVER_CHAT_DELTA_VERIFY=1 also runs the full copy and diff and aborts on any difference
static int chat_delta_mode() {
    static const int mode = [] {
        const char * e = getenv("LLAMA_SERVER_CHAT_DELTA");
        const char * v = getenv("LLAMA_SERVER_CHAT_DELTA_VERIFY");
        const int m = e == nullptr || atoi(e) > 0 ? 1 : 0;
        return m != 0 && v != nullptr && atoi(v) > 0 ? 2 : m;
    }();
    return mode;
}

static std::mutex                   g_msg_pool_mtx;
static std::vector<common_chat_msg> g_msg_pool;
static size_t                       g_msg_pool_bytes = 0;
static constexpr size_t             k_msg_pool_max   = 64;

static size_t env_bytes(const char * bytes_env, const char * mib_env, size_t def_bytes) {
    if (const char * e = getenv(bytes_env); e != nullptr && *e != '\0') {
        return (size_t) std::max<double>(0.0, atof(e));
    }
    if (const char * e = getenv(mib_env); e != nullptr && *e != '\0') {
        return (size_t) std::max<double>(0.0, atof(e) * (1024.0 * 1024.0));
    }
    return def_bytes;
}

static size_t msg_pool_cap_bytes() {
    static const size_t cap = env_bytes("LLAMA_SERVER_MSG_POOL_BYTES", "LLAMA_SERVER_MSG_POOL_MIB", 4u << 20);
    return cap;
}

static size_t msg_held_bytes(const common_chat_msg & m) {
    size_t b = sizeof(m);
    b += m.role.capacity() + m.content.capacity() + m.reasoning_content.capacity();
    b += m.tool_name.capacity() + m.tool_call_id.capacity() + m.extra_json.capacity();
    b += m.content_parts.capacity() * sizeof(common_chat_msg_content_part);
    for (const auto & p : m.content_parts) {
        b += p.type.capacity() + p.text.capacity() + p.name.capacity();
    }
    b += m.tool_calls.capacity() * sizeof(common_chat_tool_call);
    for (const auto & c : m.tool_calls) {
        b += c.name.capacity() + c.arguments.capacity() + c.id.capacity();
    }
    return b;
}

// [msg-pool] an entry that grew far past its content gives the excess back; the pool as a whole is capped in bytes
static void msg_trim(common_chat_msg & m) {
    const auto trim_str = [](std::string & s) {
        if (s.capacity() > s.size() + 4096) {
            s.shrink_to_fit();
        }
    };
    trim_str(m.role);
    trim_str(m.content);
    trim_str(m.reasoning_content);
    trim_str(m.tool_name);
    trim_str(m.tool_call_id);
    trim_str(m.extra_json);
    if (m.content_parts.capacity() > m.content_parts.size()) {
        m.content_parts.shrink_to_fit();
    }
    for (auto & p : m.content_parts) {
        trim_str(p.type);
        trim_str(p.text);
        trim_str(p.name);
    }
    if (m.tool_calls.capacity() > m.tool_calls.size()) {
        m.tool_calls.shrink_to_fit();
    }
    for (auto & c : m.tool_calls) {
        trim_str(c.name);
        trim_str(c.arguments);
        trim_str(c.id);
    }
}

static void msg_assign(common_chat_msg & dst, const common_chat_msg & src) {
    dst.role.assign(src.role);
    dst.content.assign(src.content);
    dst.content_parts = src.content_parts;
    dst.reasoning_content.assign(src.reasoning_content);
    dst.tool_name.assign(src.tool_name);
    dst.tool_call_id.assign(src.tool_call_id);
    dst.tool_calls.resize(src.tool_calls.size());
    for (size_t i = 0; i < src.tool_calls.size(); i++) {
        dst.tool_calls[i].name.assign(src.tool_calls[i].name);
        dst.tool_calls[i].arguments.assign(src.tool_calls[i].arguments);
        dst.tool_calls[i].id.assign(src.tool_calls[i].id);
    }
}

task_result_state::task_result_state(common_chat_session session)
    : chat_session(std::move(session))
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
    if (chat_delta_mode() > 0) {
        std::lock_guard<std::mutex> lk(g_msg_pool_mtx);
        if (!g_msg_pool.empty()) {
            g_msg_pool_bytes -= msg_held_bytes(g_msg_pool.back());
            chat_msg = std::move(g_msg_pool.back());
            g_msg_pool.pop_back();
        }
    }
    msg_assign(chat_msg, chat_session.msg());
}

task_result_state::~task_result_state() {
    if (chat_delta_mode() > 0 && chat_msg.content.capacity() + chat_msg.reasoning_content.capacity() > 256) {
        msg_trim(chat_msg);
        const size_t n = msg_held_bytes(chat_msg);
        std::lock_guard<std::mutex> lk(g_msg_pool_mtx);
        const size_t cap = msg_pool_cap_bytes();
        while (!g_msg_pool.empty() && (g_msg_pool.size() >= k_msg_pool_max || g_msg_pool_bytes + n > cap)) {
            g_msg_pool_bytes -= msg_held_bytes(g_msg_pool.front());
            g_msg_pool.erase(g_msg_pool.begin());
        }
        if (g_msg_pool.size() < k_msg_pool_max && g_msg_pool_bytes + n <= cap) {
            g_msg_pool_bytes += n;
            g_msg_pool.push_back(std::move(chat_msg));
        }
    }
}

// how cur relates to prev: equal, prev with bytes appended, a prefix of prev, or neither
enum class field_change { same, grew, shrank, other };

static field_change field_compare(const std::string & prev, const std::string & cur) {
    if (cur.size() >= prev.size() && memcmp(cur.data(), prev.data(), prev.size()) == 0) {
        return cur.size() == prev.size() ? field_change::same : field_change::grew;
    }
    if (cur.size() < prev.size() && memcmp(cur.data(), prev.data(), cur.size()) == 0) {
        return field_change::shrank;
    }
    return field_change::other;
}

static void field_apply(std::string & prev, const std::string & cur, field_change c) {
    if (c == field_change::grew) {
        prev.append(cur, prev.size(), std::string::npos);
    } else if (c == field_change::shrank) {
        prev.resize(cur.size());
    }
}

bool task_result_state::update_chat_msg_delta(const common_chat_msg & new_msg, bool is_partial,
                                              std::vector<common_chat_msg_diff> & diffs) {
    common_chat_msg & prv = chat_msg;
    // the same checks and the same diffs as common_chat_msg_diff::compute_diffs(prv, new_msg with ids); anything
    // compute_diffs would reject takes the full path, which reports it
    if (new_msg.tool_calls.size() < prv.tool_calls.size() || new_msg.role != prv.role || new_msg.tool_name != prv.tool_name ||
        new_msg.tool_call_id != prv.tool_call_id || new_msg.content_parts != prv.content_parts) {
        return false;
    }
    const field_change c_reason  = field_compare(prv.reasoning_content, new_msg.reasoning_content);
    const field_change c_content = field_compare(prv.content, new_msg.content);
    if (c_reason == field_change::other || c_content == field_change::other) {
        return false;
    }
    // ids as set_tool_call_ids() gives them
    for (size_t i = generated_tool_call_ids.size(); i < new_msg.tool_calls.size(); i++) {
        const std::string & id = new_msg.tool_calls[i].id;
        generated_tool_call_ids.push_back(id.empty() ? gen_tool_call_id() : id);
    }
    const size_t n_prv = prv.tool_calls.size();
    field_change c_args = field_change::same;
    if (n_prv > 0) {
        const auto & pref = prv.tool_calls[n_prv - 1];
        const auto & newf = new_msg.tool_calls[n_prv - 1];
        if (pref.name != newf.name && !pref.name.empty() && !newf.name.empty() && newf.name.rfind(pref.name, 0) != 0) {
            return false;
        }
        c_args = field_compare(pref.arguments, newf.arguments);
        if (c_args == field_change::other) {
            return false;
        }
    }

    diffs.clear();
    diffs.reserve(new_msg.tool_calls.size() > n_prv ? new_msg.tool_calls.size() - n_prv + 3 : 3);
    if (c_reason != field_change::same) {
        auto & d = diffs.emplace_back();
        if (c_reason == field_change::grew) {
            d.reasoning_content_delta.assign(new_msg.reasoning_content, prv.reasoning_content.size(), std::string::npos);
        } else {
            d.reasoning_content_delta.clear();
        }
    }
    if (c_content != field_change::same) {
        auto & d = diffs.emplace_back();
        if (c_content == field_change::grew) {
            d.content_delta.assign(new_msg.content, prv.content.size(), std::string::npos);
        } else {
            d.content_delta.clear();
        }
    }
    if (n_prv > 0) {
        const size_t idx = n_prv - 1;
        auto &       pref = prv.tool_calls[idx];
        const auto & newf = new_msg.tool_calls[idx];
        const std::string & new_id = generated_tool_call_ids[idx];
        const bool head = pref.id != new_id || pref.name != newf.name;
        if (c_args == field_change::grew || head) {
            auto & d = diffs.emplace_back();
            d.tool_call_index = idx;
            if (head) {
                d.tool_call_delta.id   = new_id;
                d.tool_call_delta.name = newf.name;
            }
            if (c_args == field_change::grew) {
                d.tool_call_delta.arguments.assign(newf.arguments, pref.arguments.size(), std::string::npos);
            }
        }
        field_apply(pref.arguments, newf.arguments, c_args);
        pref.name.assign(newf.name);
        pref.id.assign(new_id);
    }
    for (size_t idx = n_prv; idx < new_msg.tool_calls.size(); idx++) {
        auto & d = diffs.emplace_back();
        d.tool_call_index = idx;
        d.tool_call_delta = new_msg.tool_calls[idx];
        d.tool_call_delta.id = generated_tool_call_ids[idx];
        prv.tool_calls.push_back(d.tool_call_delta);
    }
    field_apply(prv.reasoning_content, new_msg.reasoning_content, c_reason);
    field_apply(prv.content, new_msg.content, c_content);
    // the calls before the last one are done: their names and ids follow the parser's, and the final message is
    // the parser's whole
    for (size_t i = 0; i + 1 < n_prv; i++) {
        if (prv.tool_calls[i].name != new_msg.tool_calls[i].name) {
            prv.tool_calls[i].name.assign(new_msg.tool_calls[i].name);
        }
    }
    if (!is_partial) {
        msg_assign(prv, new_msg);
        prv.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
    }
    return true;
}

const common_chat_msg & task_result_state::update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    const common_chat_msg & new_msg = is_partial ? chat_session.feed(added) : chat_session.finish(added);
    if (new_msg.empty()) {
        return chat_msg;
    }
    std::vector<common_chat_msg_diff> & out = filter_tool_calls ? raw_diffs : diffs;
    const int delta = chat_delta_mode();
    common_chat_msg before;
    if (delta == 2) {
        before = chat_msg;
    }
    if (delta > 0 && update_chat_msg_delta(new_msg, is_partial, out)) {
        if (delta == 2) {
            common_chat_msg expect = new_msg;
            std::vector<std::string> ids = generated_tool_call_ids;
            expect.set_tool_call_ids(ids, gen_tool_call_id);
            const auto want = common_chat_msg_diff::compute_diffs(before, expect);
            bool ok = want.size() == out.size();
            for (size_t i = 0; ok && i < want.size(); i++) {
                ok = want[i] == out[i] && want[i].reasoning_content_delta == out[i].reasoning_content_delta;
            }
            ok = ok && expect.content == chat_msg.content && expect.reasoning_content == chat_msg.reasoning_content &&
                 expect.tool_calls.size() == chat_msg.tool_calls.size() &&
                 (expect.tool_calls.empty() || expect.tool_calls.back() == chat_msg.tool_calls.back());
            if (!is_partial) {
                ok = ok && expect == chat_msg;
            }
            if (!ok) {
                GGML_ABORT("LLAMA_SERVER_CHAT_DELTA_VERIFY: the delta update differs from the full diff");
            }
        }
    } else {
        // the previous message moves to chat_msg_prev, and the new one is assigned into the buffers of the one before
        std::swap(chat_msg, chat_msg_prev);
        chat_msg = new_msg;
        chat_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        common_chat_msg_diff::compute_diffs(chat_msg_prev, chat_msg, out);
    }
    {
        if (filter_tool_calls) {
            for (auto & d : raw_diffs) {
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
        {"eta_ms",    eta_ms()},
    };
}

static std::string string_lstrip_space(const std::string & str) {
    const size_t start = str.find_first_not_of(" \t\n\r");
    return start == std::string::npos ? std::string() : str.substr(start);
}

// Preserve the documented /completion stop_type values. Responses maps the detailed causes separately.
static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:               return "eos";
        case STOP_TYPE_WORD:              return "word";
        case STOP_TYPE_LIMIT_TOKEN:
        case STOP_TYPE_LIMIT_CONTEXT:
        case STOP_TYPE_LIMIT_INDENTATION:
        case STOP_TYPE_LIMIT_TIME:        return "limit";
        default:                          return "none";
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
        {"content",             content.text},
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
                {"text",          content.text},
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

// [cut-call] a lenient final parse returns a call cut mid-arguments with those arguments as they stood
void server_task_result_cmpl_final::drop_unparsed_tool_calls() {
    auto & calls = oaicompat_msg.tool_calls;
    const size_t n_before = calls.size();
    calls.erase(std::remove_if(calls.begin(), calls.end(), [](const common_chat_tool_call & tc) {
        return !tc.arguments.empty() && json::parse_no_throw(tc.arguments).is_discarded();
    }), calls.end());
    if (calls.size() != n_before) {
        LOG_WRN("dropped %zu tool call(s) with unparseable arguments, stop type %d\n", n_before - calls.size(), (int) stop);
    }
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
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

struct responses_termination {
    bool incomplete;
    json incomplete_details;

    const char * status() const { return incomplete ? "incomplete" : "completed"; }
    const char * event()  const { return incomplete ? "response.incomplete" : "response.completed"; }
};

static const char * responses_incomplete_reason(stop_type stop) {
    switch (stop) {
        case STOP_TYPE_LIMIT_TOKEN:       return "max_output_tokens";
        case STOP_TYPE_LIMIT_CONTEXT:     return "context_limit";
        case STOP_TYPE_LIMIT_INDENTATION: return "indentation_limit";
        case STOP_TYPE_LIMIT_TIME:        return "time_limit";
        case STOP_TYPE_NONE:
        case STOP_TYPE_EOS:
        case STOP_TYPE_WORD:              return nullptr;
    }
    GGML_ABORT("invalid stop type");
}

static responses_termination responses_termination_for(stop_type stop) {
    if (const char * reason = responses_incomplete_reason(stop)) {
        return {true, json {{"reason", reason}}};
    }
    return {false, nullptr};
}

static bool responses_tool_call_incomplete(stop_type stop, size_t call_index, size_t call_count) {
    // A cutoff can happen after the final call closes. Without parser boundaries, assume it did not close.
    return responses_incomplete_reason(stop) != nullptr && call_index + 1 == call_count;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    const auto termination = responses_termination_for(stop);

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    std::vector<json> output;

    const bool message_incomplete   = termination.incomplete && msg.tool_calls.empty();
    const bool reasoning_incomplete = message_incomplete && msg.content.empty();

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
            {"status",            reasoning_incomplete ? "incomplete" : "completed"},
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
            {"status", message_incomplete ? "incomplete" : "completed"},
            {"type",   "message"},
        });
    }

    const auto & tool_calls = msg.tool_calls;
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        const auto & tool_call = tool_calls[i];
        const bool call_incomplete = responses_tool_call_incomplete(stop, i, tool_calls.size());
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    call_incomplete ? "incomplete" : "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at",       termination.incomplete ? json(nullptr) : json(t)},
        {"created_at",         t},
        {"id",                 oai_resp_id},
        {"model",              oaicompat_model},
        {"object",             "response"},
        {"output",             output},
        {"status",             termination.status()},
        {"incomplete_details", termination.incomplete_details},
        {"usage",              json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    const auto termination = responses_termination_for(stop);
    const bool message_incomplete   = termination.incomplete && oaicompat_msg.tool_calls.empty();
    const bool reasoning_incomplete = message_incomplete && oaicompat_msg.content.empty();

    std::vector<json> server_sent_events;
    std::vector<json> output;
    size_t output_index = 0;

    if (oaicompat_msg.reasoning_content != "") {
        const size_t item_output_index = output_index++;
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            reasoning_incomplete ? "incomplete" : "completed"},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        const size_t item_output_index = output_index++;
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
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
                {"output_index", item_output_index},
                {"content_index", 0},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  message_incomplete ? "incomplete" : "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    const auto & tool_calls = oaicompat_msg.tool_calls;
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        const auto & tool_call = tool_calls[i];
        const bool call_incomplete = responses_tool_call_incomplete(stop, i, tool_calls.size());
        const size_t item_output_index = output_index++;
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    call_incomplete ? "incomplete" : "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        if (!call_incomplete) {
            server_sent_events.push_back(json {
                {"event", "response.function_call_arguments.done"},
                {"data", json {
                    {"type",         "response.function_call_arguments.done"},
                    {"item_id",      output_item.at("id")},
                    {"output_index", item_output_index},
                    {"arguments",    tool_call.arguments},
                }}
            });
        }
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", termination.event()},
        {"data", json {
            {"type", termination.event()},
            {"response", json {
                {"id",                 oai_resp_id},
                {"object",             "response"},
                {"created_at",         t},
                {"completed_at",       termination.incomplete ? json(nullptr) : json(t)},
                {"status",             termination.status()},
                {"incomplete_details", termination.incomplete_details},
                {"model",              oaicompat_model},
                {"output",             output},
                {"usage",              json {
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
        {"text",  string_lstrip_space(oaicompat_msg.content)},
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
        msg.content = content.text;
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

    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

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

    if (stats.is_set()) {
        events.back().at("data")["timings"] = stats.to_json();
    }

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
// [result-cap] bytes a result holds; what the per-task result queue budget counts, and what the pools retain
static size_t prob_output_held_bytes(const completion_token_output & p) {
    size_t b = p.text_to_send.capacity();
    b += p.probs.capacity() * sizeof(completion_token_output::prob_info);
    for (const auto & q : p.probs) {
        b += q.txt.capacity();
    }
    return b;
}

static size_t partial_retained_bytes(const server_task_result_cmpl_partial & r) {
    size_t b = sizeof(r);
    b += r.content.text.capacity() + r.content.tokens.capacity() * sizeof(llama_token);
    b += r.tokens.capacity() * sizeof(llama_token);
    b += prob_output_held_bytes(r.prob_output);
    b += r.oaicompat_model.capacity() + r.oaicompat_cmpl_id.capacity();
    b += r.oaicompat_msg_diffs.capacity() * sizeof(common_chat_msg_diff);
    b += r.oai_resp_id.capacity() + r.oai_resp_reasoning_id.capacity() + r.oai_resp_message_id.capacity() +
         r.oai_resp_fc_id.capacity();
    return b;
}

size_t server_task_result_cmpl_partial::bytes_held() const {
    return partial_retained_bytes(*this);
}

static void partial_release_buffers(server_task_result_cmpl_partial & r) {
    std::string().swap(r.content.text);
    std::vector<llama_token>().swap(r.content.tokens);
    std::vector<llama_token>().swap(r.tokens);
    std::string().swap(r.prob_output.text_to_send);
    std::vector<completion_token_output::prob_info>().swap(r.prob_output.probs);
    std::string().swap(r.oaicompat_model);
    std::string().swap(r.oaicompat_cmpl_id);
    std::vector<common_chat_msg_diff>().swap(r.oaicompat_msg_diffs);
    std::string().swap(r.oai_resp_id);
    std::string().swap(r.oai_resp_reasoning_id);
    std::string().swap(r.oai_resp_message_id);
    std::string().swap(r.oai_resp_fc_id);
}

// the free list of partial results: bounded in entries and bytes, the rest are deleted
static std::mutex                                     g_partial_pool_mtx;
static std::vector<server_task_result_cmpl_partial *> g_partial_pool;
static size_t                                         g_partial_pool_bytes = 0;
static constexpr size_t                               k_partial_pool_max    = 256;
// one recycled result keeps its buffers only while they fit this budget; a bigger one hands them back
static constexpr size_t                               k_partial_keep_bytes  = 16u << 10;

static size_t partial_pool_cap_bytes() {
    return env_bytes("LLAMA_SERVER_PARTIAL_POOL_BYTES", "LLAMA_SERVER_PARTIAL_POOL_MIB", 2u << 20);
}

std::unique_ptr<server_task_result_cmpl_partial, server_task_result_deleter> server_task_result_cmpl_partial::acquire() {
    {
        std::lock_guard<std::mutex> lock(g_partial_pool_mtx);
        if (!g_partial_pool.empty()) {
            server_task_result_cmpl_partial * res = g_partial_pool.back();
            g_partial_pool.pop_back();
            g_partial_pool_bytes -= partial_retained_bytes(*res);
            return std::unique_ptr<server_task_result_cmpl_partial, server_task_result_deleter>(res);
        }
    }
    return std::unique_ptr<server_task_result_cmpl_partial, server_task_result_deleter>(new server_task_result_cmpl_partial());
}

void server_task_result_cmpl_partial::recycle() {
    // assigning a default-built result resets every field and keeps the strings' and vectors' capacity
    static const server_task_result_cmpl_partial k_clean{};
    *this = k_clean;

    // an oversized buffer is not kept for the process life: release them all when over the budget
    if (partial_retained_bytes(*this) > k_partial_keep_bytes) {
        partial_release_buffers(*this);
    }
    const size_t kept = partial_retained_bytes(*this);

    std::lock_guard<std::mutex> lock(g_partial_pool_mtx);
    if (g_partial_pool.capacity() == 0) {
        g_partial_pool.reserve(k_partial_pool_max);
    }
    if (g_partial_pool.size() < k_partial_pool_max && g_partial_pool_bytes + kept <= partial_pool_cap_bytes()) {
        g_partial_pool_bytes += kept;
        g_partial_pool.push_back(this);
        return;
    }
    delete this;
}

void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;
    asr_text_started       = state.asr_text_started;

    oai_resp_created       = state.oai_resp_created;
    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
        // only the Responses format reads the ids, and copying them allocates on every token
        oai_resp_id           = state.oai_resp_id;
        oai_resp_reasoning_id = state.oai_resp_reasoning_id;
        oai_resp_message_id   = state.oai_resp_message_id;
        oai_resp_fc_id        = state.oai_resp_fc_id;
    }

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
        if (!string_lstrip_space(diff.content_delta).empty()) {
            state.asr_text_started = true;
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
        {"content",          content.text},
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
                {"text",          content.text},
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
                        {"output_index", 0},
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
                    {"output_index", 0},
                    {"content_index", 0},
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
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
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
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"content_index", 0},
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
                    {"output_index", anthropic_has_reasoning ? 1 : 0},
                    {"content_index", 0},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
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
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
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
    // only the parsed content is the transcript, e.g. the "language XXX" prefix of Qwen3-ASR is reasoning
    json events = json::array();
    bool started = asr_text_started;
    for (const auto & diff : oaicompat_msg_diffs) {
        // no leading space in the transcript
        const std::string delta = started ? diff.content_delta : string_lstrip_space(diff.content_delta);
        if (!delta.empty()) {
            events.push_back({
                {"type", "transcript.text.delta"},
                {"delta", delta},
            });
            started = true;
        }
    }
    return events;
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
// server_task_result_tts
//
json server_task_result_realtime::to_json() {
    return json {
        {"text",          content.text},
        {"n_samples",     audio.size()},
        {"response_done", response_done},
        {"cancelled",     cancelled},
        {"n_decoded",     n_decoded},
    };
}

json server_task_result_tts::to_json() {
    return json {
        {"sample_rate", sample_rate},
        {"n_bytes",     audio.size()},
        {"final",       final},
    };
}

//
// server_task_result_decision
//
json server_task_result_decision::to_json() {
    return json {
        {"index",            index},
        {"scores",           scores},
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
    // the pool's figures sit at the top of the answer, beside the slots themselves: a client that polls this
    // during a prefill is asking how much of the pool is in use, not only what each slot is doing
    return json{
        {"pool_size",        pool_size},
        {"pool_cells_held",  pool_cells_held},
        {"slots",            slots_data},
    };
}

json server_task_result_cache_probe::to_json() {
    return data;
}

json server_task_result_metrics::to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return json{};
}

// whole numbers are printed in full, the default stream precision rounds them to 6 digits
static std::string metric_value_str(double value) {
    if (value == std::floor(value) && std::fabs(value) < 9007199254740992.0) { // 2^53
        return std::to_string((int64_t) value);
    }

    std::ostringstream ss;
    ss << value;
    return ss.str();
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
            "batch_prompt_tokens_total",
            "Prompt tokens decoded by the main batch, moved after every successful decode",
            (double) metrics.batch_prompt_tokens
        }, {
            "batch_gen_tokens_total",
            "Generation tokens decoded by the main batch, speculative ones accepted included, moved after every successful decode",
            (double) metrics.batch_gen_tokens
        }, {
            "batch_decode_seconds_total",
            "Wall time spent inside llama_decode",
            metrics.batch_decode_us / 1.e6
        }, {
            "server_loop_busy_seconds_total",
            "Wall time the update loop spent running work, the waits for new work excluded",
            metrics.loop_busy_us / 1.e6
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "kv_preemptions_total",
            "Requests paused to recompute later because the KV cache was full",
            (double) metrics.n_kv_preempted
        }, {
            "kv_preempted_tokens_total",
            "Tokens whose KV cells were freed by preemption and must be recomputed",
            (double) metrics.n_kv_preempted_tokens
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
        }, {
            "spec_rounds_device_total",
            "Speculative: rounds whose verdict the device's own picks decided",
            (double) metrics.n_spec_round_device
        }, {
            "spec_rounds_fallback_total",
            "Speculative: rounds that asked for the device verdict and fell back to the host chain",
            (double) metrics.n_spec_round_fallback
        }, {
            "spec_rounds_fallback_grammar_total",
            "Speculative: fallback rounds declined by a grammar mask (trigger seen, or its state cannot be read)",
            (double) metrics.n_spec_round_fb_grammar
        }, {
            "restores_dropped_total",
            "Sliced restores dropped because their task went away (a client's cancel is not counted), each releasing the seat it was filling",
            (double) metrics.n_restore_dropped
        }, {
            "restores_cancelled_total",
            "Sliced restores ended because their client cancelled the request while it waited",
            (double) metrics.n_restore_cancelled
        }, {
            "spec_rounds_fallback_budget_total",
            "Speculative: fallback rounds declined by a reasoning budget that is forcing",
            (double) metrics.n_spec_round_fb_budget
        }, {
            "spec_rounds_fallback_other_total",
            "Speculative: fallback rounds with no device picks to read (pre-sampling probs, an unbound chain)",
            (double) metrics.n_spec_round_fb_other
        }, {
            "prompt_cache_disk_saves_total",
            "Disk prompt cache: Number of prompts saved",
            (double) cache_disk.n_saves
        }, {
            "prompt_cache_disk_save_bytes_total",
            "Disk prompt cache: Number of bytes written",
            (double) cache_disk.size_saved
        }, {
            "prompt_cache_disk_save_seconds_total",
            "Disk prompt cache: Total time spent saving prompts",
            cache_disk.t_save / 1.e6
        }, {
            "prompt_cache_disk_loads_total",
            "Disk prompt cache: Number of prompts loaded",
            (double) cache_disk.n_loads
        }, {
            "prompt_cache_disk_load_bytes_total",
            "Disk prompt cache: Number of bytes read",
            (double) cache_disk.size_loaded
        }, {
            "prompt_cache_disk_load_seconds_total",
            "Disk prompt cache: Total time spent loading prompts",
            cache_disk.t_load / 1.e6
        }, {
            "prompt_cache_disk_evictions_total",
            "Disk prompt cache: Number of files removed to stay under the size limit",
            (double) cache_disk.n_evictions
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
        }, {
            "pool_size",
            "Cells the context pool holds, which is llama_n_ctx of the target context",
            (double) pool_size
        }, {
            "pool_cells_held",
            "Cells the sequences with an id hold, prompt and generated tokens",
            (double) pool_cells_held
        }, {
            "prompt_cache_disk_files",
            "Disk prompt cache: Number of files in the directory",
            (double) cache_disk.n_files
        }, {
            "prompt_cache_disk_bytes",
            "Disk prompt cache: Size of the directory in bytes",
            (double) cache_disk.size
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << metric_value_str(item.value) << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    prometheus << "# HELP llamacpp:prompt_cache_disk_skips_total Disk prompt cache: Number of saves skipped by reason\n"
               << "# TYPE llamacpp:prompt_cache_disk_skips_total counter\n"
               << "llamacpp:prompt_cache_disk_skips_total{reason=\"lora\"} "       << cache_disk.n_skips_lora       << "\n"
               << "llamacpp:prompt_cache_disk_skips_total{reason=\"min_tokens\"} " << cache_disk.n_skips_min_tokens << "\n"
               << "llamacpp:prompt_cache_disk_skips_total{reason=\"quota\"} "      << cache_disk.n_skips_quota      << "\n";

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

    // [priority] the queued prefill split by class: a router pricing an interactive turn counts only
    // the interactive queue plus aged batch, so the split has to exist on the wire
    prometheus << "# HELP llamacpp:prefill_tokens_queued Prompt tokens not yet prefilled, by the class the request asked for\n"
               << "# TYPE llamacpp:prefill_tokens_queued gauge\n"
               << "llamacpp:prefill_tokens_queued{priority=\"interactive\"} " << prefill_queued_interactive << "\n"
               << "llamacpp:prefill_tokens_queued{priority=\"batch\"} "       << prefill_queued_batch << "\n";

    // [rt-sched] per class: tokens, a sequence's recent rate, and its gaps - per token and per emission (a
    // speculative step emits several tokens at once, the reader sees the gap). Recorded with --rt-sched off too
    {
        const auto & rt = metrics.rt;
        static const char * const cls[2] = { "interactive", "background" };
        prometheus << "# HELP llamacpp:rt_tokens_total Generated tokens emitted, by priority class\n"
                   << "# TYPE llamacpp:rt_tokens_total counter\n";
        for (int c = 0; c < 2; c++) {
            prometheus << "llamacpp:rt_tokens_total{priority=\"" << cls[c] << "\"} " << rt.tokens[c] << "\n";
        }
        prometheus << "# HELP llamacpp:rt_tokens_per_second One sequence's generation rate over the last 30 s, by class\n"
                   << "# TYPE llamacpp:rt_tokens_per_second gauge\n";
        for (int c = 0; c < 2; c++) {
            prometheus << "llamacpp:rt_tokens_per_second{priority=\"" << cls[c] << "\"} " << rt.tps[c] << "\n";
        }
        prometheus << "# HELP llamacpp:rt_itl_ms Inter-token latency over the last 30 s, ms per token, by class\n"
                   << "# TYPE llamacpp:rt_itl_ms gauge\n";
        for (int c = 0; c < 2; c++) {
            prometheus << "llamacpp:rt_itl_ms{priority=\"" << cls[c] << "\",quantile=\"0.5\"} "  << rt.itl_p50[c] << "\n"
                       << "llamacpp:rt_itl_ms{priority=\"" << cls[c] << "\",quantile=\"0.95\"} " << rt.itl_p95[c] << "\n";
        }
        prometheus << "# HELP llamacpp:rt_gap_ms Time between two emissions of one sequence over the last 30 s, by class\n"
                   << "# TYPE llamacpp:rt_gap_ms gauge\n";
        for (int c = 0; c < 2; c++) {
            prometheus << "llamacpp:rt_gap_ms{priority=\"" << cls[c] << "\",quantile=\"0.5\"} "  << rt.gap_p50[c] << "\n"
                       << "llamacpp:rt_gap_ms{priority=\"" << cls[c] << "\",quantile=\"0.95\"} " << rt.gap_p95[c] << "\n";
        }
        prometheus << "# HELP llamacpp:rt_steps_total Steps while a split was possible: fast left the slow set out, full carried it, merged did not pay to split\n"
                   << "# TYPE llamacpp:rt_steps_total counter\n"
                   << "llamacpp:rt_steps_total{kind=\"fast\"} "   << rt.steps_fast   << "\n"
                   << "llamacpp:rt_steps_total{kind=\"full\"} "   << rt.steps_full   << "\n"
                   << "llamacpp:rt_steps_total{kind=\"merged\"} " << rt.steps_merged << "\n";
    }

    // [l2-wear] the disk tier's bytes by what they are and by what made them be written, plus what the tier wrote
    // that no restore ever read. Cumulative from process start, so a scrape gap loses nothing, and labelled rather
    // than one name per case so a query can sum a whole axis
    {
        static const char * const kinds[] = {
            "header", "main", "draft", "checkpoints", "rows", "draft_rows", "chunk_rows", "tail",
        };
        static const char * const triggers[] = {
            "per_turn", "idle", "evict", "shutdown", "mirror", "chunk", "tip", "ingest", "periodic",
            "ckpt_tier",
        };
        static_assert(sizeof(triggers) / sizeof(triggers[0]) == L2_WEAR_TRIGGER_COUNT, "a trigger without a label");
        static const char * const depths[] = {
            "newest", "second", "third", "deeper",
        };

        prometheus << "# HELP llamacpp:cache_write_bytes_total Bytes the disk cache tier wrote, by the kind of byte\n"
                   << "# TYPE llamacpp:cache_write_bytes_total counter\n";
        for (int i = 0; i < L2_WEAR_KIND_COUNT; i++) {
            prometheus << "llamacpp:cache_write_bytes_total{kind=\"" << kinds[i] << "\"} "
                       << metrics.l2_wear.kind[i] << "\n";
        }

        prometheus << "# HELP llamacpp:cache_write_trigger_bytes_total Bytes the disk cache tier wrote, by what made the write happen\n"
                   << "# TYPE llamacpp:cache_write_trigger_bytes_total counter\n";
        for (int i = 0; i < L2_WEAR_TRIGGER_COUNT; i++) {
            prometheus << "llamacpp:cache_write_trigger_bytes_total{trigger=\"" << triggers[i] << "\"} "
                       << metrics.l2_wear.trigger[i] << "\n";
        }

        prometheus << "# HELP llamacpp:cache_records_total Records whose bytes reached the disk\n"
                   << "# TYPE llamacpp:cache_records_total counter\n"
                   << "llamacpp:cache_records_total " << metrics.l2_wear.records << "\n"
                   << "# HELP llamacpp:cache_records_never_read_total Records unlinked without any restore reading them\n"
                   << "# TYPE llamacpp:cache_records_never_read_total counter\n"
                   << "llamacpp:cache_records_never_read_total " << metrics.l2_wear.records_never_read << "\n"
                   << "# HELP llamacpp:cache_records_never_read_bytes_total Bytes of the records no restore ever read\n"
                   << "# TYPE llamacpp:cache_records_never_read_bytes_total counter\n"
                   << "llamacpp:cache_records_never_read_bytes_total " << metrics.l2_wear.bytes_never_read << "\n"
                   << "# HELP llamacpp:cache_checkpoint_uses_total Restores that resumed from a checkpoint, by its depth below the newest\n"
                   << "# TYPE llamacpp:cache_checkpoint_uses_total counter\n";
        for (int i = 0; i < L2_WEAR_CKPT_DEPTH_COUNT; i++) {
            prometheus << "llamacpp:cache_checkpoint_uses_total{depth=\"" << depths[i] << "\"} "
                       << metrics.l2_wear.ckpt_uses[i] << "\n";
        }

        // [spill-cost] the writes the disk write gates kept off the disk, by which gate refused them
        {
            static const char * const gates[] = { "retention", "worth", "budget" };
            static_assert(sizeof(gates) / sizeof(gates[0]) == L2_GATE_COUNT, "a gate without a label");
            prometheus << "# HELP llamacpp:cache_write_refused_total Writes the disk cache tier's gates refused, by gate\n"
                       << "# TYPE llamacpp:cache_write_refused_total counter\n";
            for (int i = 0; i < L2_GATE_COUNT; i++) {
                prometheus << "llamacpp:cache_write_refused_total{gate=\"" << gates[i] << "\"} "
                           << metrics.l2_wear.refused_n[i] << "\n";
            }
            prometheus << "# HELP llamacpp:cache_write_refused_bytes_total Bytes the disk cache tier's gates kept off the disk\n"
                       << "# TYPE llamacpp:cache_write_refused_bytes_total counter\n";
            for (int i = 0; i < L2_GATE_COUNT; i++) {
                prometheus << "llamacpp:cache_write_refused_bytes_total{gate=\"" << gates[i] << "\"} "
                           << metrics.l2_wear.refused[i] << "\n";
            }
        }

        // [ram-first] what the RAM tier holds and serves, and the disk bytes each class cost
        const auto & w = metrics.l2_wear;
        prometheus << "# HELP llamacpp:cache_class_write_bytes_total Bytes the disk cache tier wrote, by request class\n"
                   << "# TYPE llamacpp:cache_class_write_bytes_total counter\n"
                   << "llamacpp:cache_class_write_bytes_total{class=\"interactive\"} " << w.class_bytes[0] << "\n"
                   << "llamacpp:cache_class_write_bytes_total{class=\"batch\"} " << w.class_bytes[1] << "\n"
                   << "# HELP llamacpp:cache_restores_total Cache restores, by where the state came from\n"
                   << "# TYPE llamacpp:cache_restores_total counter\n"
                   << "llamacpp:cache_restores_total{source=\"ram\"} " << w.restores_ram << "\n"
                   << "llamacpp:cache_restores_total{source=\"disk\"} " << w.restores_disk << "\n"
                   << "# HELP llamacpp:cache_ram_entries RAM-tier entries resident now\n"
                   << "# TYPE llamacpp:cache_ram_entries gauge\n"
                   << "llamacpp:cache_ram_entries " << w.ram_resident << "\n"
                   << "# HELP llamacpp:cache_ram_bytes Bytes the resident RAM-tier entries hold\n"
                   << "# TYPE llamacpp:cache_ram_bytes gauge\n"
                   << "llamacpp:cache_ram_bytes " << w.ram_resident_bytes << "\n"
                   << "# HELP llamacpp:cache_ram_dropped_total RAM-tier entries let go without a disk write\n"
                   << "# TYPE llamacpp:cache_ram_dropped_total counter\n"
                   << "llamacpp:cache_ram_dropped_total " << w.ram_dropped << "\n"
                   << "# HELP llamacpp:cache_ram_dropped_bytes_total Bytes of RAM-tier entries let go without a disk write\n"
                   << "# TYPE llamacpp:cache_ram_dropped_bytes_total counter\n"
                   << "llamacpp:cache_ram_dropped_bytes_total " << w.ram_dropped_bytes << "\n"
                   << "# HELP llamacpp:cache_ram_evicted_written_total RAM-tier entries written to disk to be evicted\n"
                   << "# TYPE llamacpp:cache_ram_evicted_written_total counter\n"
                   << "llamacpp:cache_ram_evicted_written_total " << w.ram_evicted_written << "\n"
                   << "# HELP llamacpp:cache_ram_budget_bytes The RAM tier's budget now, and as configured\n"
                   << "# TYPE llamacpp:cache_ram_budget_bytes gauge\n"
                   << "llamacpp:cache_ram_budget_bytes{kind=\"now\"} " << w.ram_budget << "\n"
                   << "llamacpp:cache_ram_budget_bytes{kind=\"configured\"} " << w.ram_budget_cfg << "\n"
                   << "# HELP llamacpp:cache_periodic_writes_total Writes the periodic checkpointer staged\n"
                   << "# TYPE llamacpp:cache_periodic_writes_total counter\n"
                   << "llamacpp:cache_periodic_writes_total " << w.periodic_writes << "\n"
                   << "# HELP llamacpp:cache_tokens_processed_total Prompt and generated tokens, the wear denominator\n"
                   << "# TYPE llamacpp:cache_tokens_processed_total counter\n"
                   << "llamacpp:cache_tokens_processed_total " << w.tokens_processed << "\n"
                   // [pipeline-memory] gauges of the bounded scheduler structures
                   << "# HELP llamacpp:cache_fwd_sent_bytes Bytes the peer-forward window dedup set holds now\n"
                   << "# TYPE llamacpp:cache_fwd_sent_bytes gauge\n"
                   << "llamacpp:cache_fwd_sent_bytes " << w.fwd_sent_bytes << "\n"
                   << "# HELP llamacpp:cache_fwd_sent_entries Peer-forward window dedup set entries held now\n"
                   << "# TYPE llamacpp:cache_fwd_sent_entries gauge\n"
                   << "llamacpp:cache_fwd_sent_entries " << w.fwd_sent_entries << "\n"
                   << "# HELP llamacpp:cache_fwd_records_bytes Bytes the peer-forward record dedup set holds now\n"
                   << "# TYPE llamacpp:cache_fwd_records_bytes gauge\n"
                   << "llamacpp:cache_fwd_records_bytes " << w.fwd_records_bytes << "\n"
                   << "# HELP llamacpp:cache_fwd_records_entries Peer-forward record dedup set entries held now\n"
                   << "# TYPE llamacpp:cache_fwd_records_entries gauge\n"
                   << "llamacpp:cache_fwd_records_entries " << w.fwd_records_entries << "\n"
                   << "# HELP llamacpp:cache_sessions_bytes Bytes the cache entries' session id lists hold now\n"
                   << "# TYPE llamacpp:cache_sessions_bytes gauge\n"
                   << "llamacpp:cache_sessions_bytes " << w.sessions_bytes << "\n"
                   << "# HELP llamacpp:cache_sessions_entries Cache entry session ids held now\n"
                   << "# TYPE llamacpp:cache_sessions_entries gauge\n"
                   << "llamacpp:cache_sessions_entries " << w.sessions_entries << "\n"
                   << "# HELP llamacpp:cache_sessions_max_entry_bytes Largest session id list one cache entry holds\n"
                   << "# TYPE llamacpp:cache_sessions_max_entry_bytes gauge\n"
                   << "llamacpp:cache_sessions_max_entry_bytes " << w.sessions_max_entry_bytes << "\n"
                   << "# HELP llamacpp:cache_sessions_log_bytes Bytes the session side log on disk holds\n"
                   << "# TYPE llamacpp:cache_sessions_log_bytes gauge\n"
                   << "llamacpp:cache_sessions_log_bytes " << w.sessions_log_bytes << "\n"
                   << "# HELP llamacpp:cache_ckpt_inline_bytes Inline checkpoint state bytes in flight now\n"
                   << "# TYPE llamacpp:cache_ckpt_inline_bytes gauge\n"
                   << "llamacpp:cache_ckpt_inline_bytes " << w.ckpt_inline_bytes << "\n"
                   << "# HELP llamacpp:cache_ckpt_inline_peak_bytes High-water mark of inline checkpoint state bytes in flight\n"
                   << "# TYPE llamacpp:cache_ckpt_inline_peak_bytes gauge\n"
                   << "llamacpp:cache_ckpt_inline_peak_bytes " << w.ckpt_inline_peak_bytes << "\n"
                   << "# HELP llamacpp:cache_owner_now_bytes Token list bytes the owner-now list holds now\n"
                   << "# TYPE llamacpp:cache_owner_now_bytes gauge\n"
                   << "llamacpp:cache_owner_now_bytes " << w.owner_now_bytes << "\n";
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
// [sse] OpenAI chat stream events written straight into the stream's buffer. Each writer mirrors the JSON its
// to_json_oaicompat_chat*() builds, key for key and in the same order, so the bytes are the same
//

static void sse_write_stats(common_json_writer & w, const server_slot_stats & st) {
    w.raw("{").key("cache_n").u64(st.n_prompt_cached);
    w.raw(",").key("prompt_n").u64(st.n_prompt_processed);
    w.raw(",").key("prompt_ms").f64(st.t_prompt_ms());
    w.raw(",").key("prompt_per_token_ms").f64(st.t_prompt_per_token_ms());
    w.raw(",").key("prompt_per_second").f64(st.n_prompt_tps());
    w.raw(",").key("predicted_n").u64(st.n_gen);
    w.raw(",").key("predicted_ms").f64(st.t_gen_ms());
    w.raw(",").key("predicted_per_token_ms").f64(st.t_gen_per_token_ms());
    w.raw(",").key("predicted_per_second").f64(st.n_gen_tps());
    w.raw(",").key("queued_ms").f64(st.t_queued_us / 1000.0);
    w.raw(",").key("gate_ms").f64(st.t_gate_us / 1000.0);
    if (st.n_draft_tokens > 0) {
        w.raw(",").key("draft_n").u64(st.n_draft_tokens);
        w.raw(",").key("draft_n_accepted").u64(st.n_draft_accepted);
    }
    w.raw("}");
}

static void sse_write_progress(common_json_writer & w, const result_prompt_progress & p) {
    w.raw("{").key("total").i64(p.total);
    w.raw(",").key("cache").i64(p.cache);
    w.raw(",").key("processed").i64(p.processed);
    w.raw(",").key("time_ms").i64(p.time_ms);
    w.raw(",").key("eta_ms").i64(p.eta_ms());
    w.raw("}");
}

// server_chat_msg_diff_to_json_oaicompat()
static void sse_write_diff(common_json_writer & w, const common_chat_msg_diff & diff) {
    bool any = false;
    const auto sep = [&]() {
        if (any) {
            w.raw(",");
        }
        any = true;
    };
    w.raw("{");
    if (!diff.reasoning_content_delta.empty()) {
        sep();
        w.key("reasoning_content").str(diff.reasoning_content_delta);
    }
    if (!diff.content_delta.empty()) {
        sep();
        w.key("content").str(diff.content_delta);
    }
    if (diff.tool_call_index != std::string::npos) {
        sep();
        w.key("tool_calls").raw("[{").key("index").u64(diff.tool_call_index);
        if (!diff.tool_call_delta.id.empty()) {
            w.raw(",").key("id").str(diff.tool_call_delta.id);
            w.raw(",").key("type").raw("\"function\"");
        }
        const auto & name = diff.tool_call_delta.name;
        const auto & args = diff.tool_call_delta.arguments;
        if (!name.empty() || !args.empty()) {
            w.raw(",").key("function").raw("{");
            if (!name.empty()) {
                w.key("name").str(name);
            }
            if (!args.empty()) {
                if (!name.empty()) {
                    w.raw(",");
                }
                w.key("arguments").str(args);
            }
            w.raw("}");
        }
        w.raw("}]");
    }
    w.raw("}");
}

// the fields after "choices" that every chunk carries
static void sse_write_chunk_tail(common_json_writer & w, std::time_t t, const std::string & id, const std::string & model) {
    w.raw(",").key("created").i64((int64_t) t);
    w.raw(",").key("id").str(id);
    w.raw(",").key("model").str(model);
    w.raw(",").key("system_fingerprint").str(llama_build_info());
    w.raw(",").key("object").raw("\"chat.completion.chunk\"");
}

bool server_task_result_cmpl_partial::write_sse_oaicompat_chat(std::string & out) {
    GGML_ASSERT(is_updated && "update() must be called before write_sse_oaicompat_chat()");
    if (is_begin || res_type != TASK_RESPONSE_TYPE_OAI_CHAT || !prob_output.probs.empty()) {
        return false;
    }

    const bool        first = n_decoded == 1;
    const std::time_t t     = std::time(0);

    const size_t n_chunks = (first || is_progress ? 1 : 0) + oaicompat_msg_diffs.size();

    common_json_writer w(out);
    for (size_t k = 0; k < n_chunks; ++k) {
        w.raw("data: {").key("choices").raw("[{").key("finish_reason").null();
        w.raw(",").key("index").u64(index);
        w.raw(",").key("delta");
        if (k == 0 && (first || is_progress)) {
            // the initial update OpenAI clients expect
            w.raw("{").key("role").raw("\"assistant\"").raw(",").key("content").null().raw("}");
        } else {
            sse_write_diff(w, oaicompat_msg_diffs[k - (first || is_progress ? 1 : 0)]);
        }
        w.raw("}]");
        sse_write_chunk_tail(w, t, oaicompat_cmpl_id, oaicompat_model);
        if (k + 1 == n_chunks) {
            if (stats.is_set()) {
                w.raw(",").key("timings");
                sse_write_stats(w, stats);
            }
            if (is_progress) {
                w.raw(",").key("prompt_progress");
                sse_write_progress(w, progress);
            }
        }
        w.raw("}\n\n");
    }

    return true;
}

bool server_task_result_cmpl_final::write_sse_oaicompat_chat(std::string & out) {
    GGML_ASSERT(is_updated && "update() must be called before write_sse_oaicompat_chat()");
    if (res_type != TASK_RESPONSE_TYPE_OAI_CHAT || !stream || verbose) {
        return false;
    }

    const std::time_t t = std::time(0);
    const char * finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    common_json_writer w(out);
    for (const auto & diff : oaicompat_msg_diffs) {
        w.raw("data: {").key("choices").raw("[{").key("finish_reason").null();
        w.raw(",").key("index").u64(index);
        w.raw(",").key("delta");
        sse_write_diff(w, diff);
        w.raw("}]");
        sse_write_chunk_tail(w, t, oaicompat_cmpl_id, oaicompat_model);
        w.raw("}\n\n");
    }

    w.raw("data: {").key("choices").raw("[{").key("finish_reason").str(finish_reason);
    w.raw(",").key("index").u64(index);
    w.raw(",").key("delta").raw("{}");
    w.raw("}]");
    sse_write_chunk_tail(w, t, oaicompat_cmpl_id, oaicompat_model);
    if (include_usage) {
        // OpenAI ends with an empty `choices` chunk that carries the usage
        w.raw("}\n\n");
        w.raw("data: {").key("choices").raw("[]");
        sse_write_chunk_tail(w, t, oaicompat_cmpl_id, oaicompat_model);
        w.raw(",").key("usage").raw("{").key("completion_tokens").i64(n_decoded);
        w.raw(",").key("prompt_tokens").i64(n_prompt_tokens);
        w.raw(",").key("total_tokens").i64(n_decoded + n_prompt_tokens);
        w.raw(",").key("prompt_tokens_details").raw("{").key("cached_tokens").i64(n_prompt_tokens_cache).raw("}");
        w.raw("}");
    }
    if (stats.is_set()) {
        w.raw(",").key("timings");
        sse_write_stats(w, stats);
    }
    w.raw("}\n\n");

    return true;
}

size_t server_task_result_cmpl_final::bytes_held() const {
    size_t b = sizeof(*this);
    b += content.text.capacity() + content.tokens.capacity() * sizeof(llama_token);
    b += tokens.capacity() * sizeof(llama_token);
    b += prompt.capacity() + stopping_word.capacity();
    b += oaicompat_model.capacity() + oaicompat_cmpl_id.capacity();
    b += response_fields.capacity() * sizeof(std::string);
    for (const auto & s : response_fields) {
        b += s.capacity();
    }
    b += probs_output.capacity() * sizeof(completion_token_output);
    for (const auto & p : probs_output) {
        b += prob_output_held_bytes(p);
    }
    b += msg_held_bytes(oaicompat_msg);
    b += oaicompat_msg_diffs.capacity() * sizeof(common_chat_msg_diff);
    b += generation_params.prediction.capacity() * sizeof(llama_token);
    b += generation_params.control_audio.capacity() * sizeof(float);
    b += generation_params.control_text.capacity();
    b += oai_resp_id.capacity() + oai_resp_reasoning_id.capacity() + oai_resp_message_id.capacity();
    return b;
}

size_t server_task_result_embd::bytes_held() const {
    size_t b = sizeof(*this);
    b += embedding.capacity() * sizeof(std::vector<float>);
    for (const auto & v : embedding) {
        b += v.capacity() * sizeof(float);
    }
    return b;
}

size_t server_task_result_realtime::bytes_held() const {
    return sizeof(*this) + content.text.capacity() + content.tokens.capacity() * sizeof(llama_token) +
           audio.capacity() * sizeof(float);
}

size_t server_task_result_tts::bytes_held() const {
    return sizeof(*this) + audio.capacity();
}

size_t server_task_result_decision::bytes_held() const {
    return sizeof(*this) + scores.capacity() * sizeof(float);
}

size_t server_task_result_error::bytes_held() const {
    return sizeof(*this) + err_msg.capacity();
}

size_t server_task_result_slots::bytes_held() const {
    // one small result per /slots scrape; serializing the json here would be a cost on the scrape path
    return sizeof(*this) + 1024;
}

size_t server_task_result_cache_probe::bytes_held() const {
    return sizeof(*this) + 1024;
}

size_t server_task_result_router::bytes_held() const {
    return sizeof(*this) + 1024;
}

void server_result_pool_stats(size_t & partial_entries, size_t & partial_bytes, size_t & partial_cap_bytes,
                              size_t & msg_entries, size_t & msg_bytes, size_t & msg_cap_bytes) {
    {
        std::lock_guard<std::mutex> lock(g_partial_pool_mtx);
        partial_entries   = g_partial_pool.size();
        partial_bytes     = g_partial_pool_bytes;
        partial_cap_bytes = partial_pool_cap_bytes();
    }
    {
        std::lock_guard<std::mutex> lock(g_msg_pool_mtx);
        msg_entries   = g_msg_pool.size();
        msg_bytes     = g_msg_pool_bytes;
        msg_cap_bytes = msg_pool_cap_bytes();
    }
}

#include "arg.h"

#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "download.h"
#include "http.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "preset.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <filesystem>
#include <fstream>
#include <list>
#include <numeric>
#include <regex>
#include <set>
#include <string>
#include <system_error>
#include <thread> // for hardware_concurrency
#include <vector>

#define LLAMA_MAX_URL_LENGTH 2084 // Maximum URL Length in Chrome: 2083

using json = common_json;
using namespace common_arg_utils;

static std::initializer_list<enum llama_example> mmproj_examples = {
    LLAMA_EXAMPLE_MTMD,
    LLAMA_EXAMPLE_SERVER,
    LLAMA_EXAMPLE_CLI,
    LLAMA_EXAMPLE_TTS,
};

static std::string read_file(const std::string & fname) {
    std::ifstream file(fname);
    if (!file) {
        throw std::runtime_error(string_format("error: failed to open file '%s'\n", fname.c_str()));
    }
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    return content;
}

static const std::vector<common_arg> & get_common_arg_defs() {
    static const std::vector<common_arg> options = [] {
        common_params params;
        auto ctx = common_params_parser_init(params, LLAMA_EXAMPLE_SERVER, nullptr);
        return ctx.options;
    }();
    return options;
}

common_arg & common_arg::set_examples(std::initializer_list<enum llama_example> examples) {
    this->examples = examples;
    return *this;
}

common_arg & common_arg::set_excludes(std::initializer_list<enum llama_example> excludes) {
    this->excludes = excludes;
    return *this;
}

common_arg & common_arg::set_env(const char * env) {
    help = help + "\n(env: " + env + ")";
    this->env = env;
    return *this;
}

common_arg & common_arg::set_sampling() {
    is_sampling = true;
    return *this;
}

common_arg & common_arg::set_spec() {
    is_spec = true;
    return *this;
}

common_arg & common_arg::set_preset_only() {
    is_preset_only = true;
    return *this;
}

bool common_arg::in_example(enum llama_example ex) {
    return examples.find(ex) != examples.end();
}

bool common_arg::is_exclude(enum llama_example ex) {
    return excludes.find(ex) != excludes.end();
}

bool common_arg::get_value_from_env(std::string & output) const {
    if (env == nullptr) return false;
    if (!args_neg.empty()) {
        // for compatibility, we need to check LLAMA_ARG_NO_ env as well
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        char * neg_value = std::getenv(neg_env.c_str());
        if (neg_value) {
            output = "0"; // falsey
            return true;
        }
    }
    char * value = std::getenv(env);
    if (value) {
        output = value;
        return true;
    }
    return false;
}

bool common_arg::has_value_from_env() const {
    if (env != nullptr && !args_neg.empty()) {
        // for compatibility, we need to check LLAMA_ARG_NO_ env as well
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        if (std::getenv(neg_env.c_str())) {
            return true;
        }
    }
    return env != nullptr && std::getenv(env);
}

static std::vector<std::string> break_str_into_lines(std::string input, size_t max_char_per_line) {
    std::vector<std::string> result;
    std::istringstream iss(input);
    std::string line;
    auto add_line = [&](const std::string& l) {
        if (l.length() <= max_char_per_line) {
            result.push_back(l);
        } else {
            std::istringstream line_stream(l);
            std::string word, current_line;
            while (line_stream >> word) {
                if (current_line.length() + !current_line.empty() + word.length() > max_char_per_line) {
                    if (!current_line.empty()) result.push_back(current_line);
                    current_line = word;
                } else {
                    current_line += (!current_line.empty() ? " " : "") + word;
                }
            }
            if (!current_line.empty()) result.push_back(current_line);
        }
    };
    while (std::getline(iss, line)) {
        add_line(line);
    }
    return result;
}

std::string common_arg::to_string() const {
    // params for printing to console
    const static int n_leading_spaces = 40;
    const static int n_char_per_line_help = 70; // TODO: detect this based on current console
    std::string leading_spaces(n_leading_spaces, ' ');

    std::ostringstream ss;
    auto all_args = get_args(); // also contains args_neg
    for (const auto & arg : all_args) {
        if (arg == all_args.front()) {
            if (all_args.size() == 1) {
                ss << arg;
            } else {
                // first arg is usually abbreviation, we need padding to make it more beautiful
                auto tmp = std::string(arg) + ", ";
                auto spaces = std::string(std::max(0, 7 - (int)tmp.size()), ' ');
                ss << tmp << spaces;
            }
        } else {
            ss << arg << (arg != all_args.back() ? ", " : "");
        }
    }
    if (value_hint) ss << " " << value_hint;
    if (value_hint_2) ss << " " << value_hint_2;
    if (ss.tellp() > n_leading_spaces - 3) {
        // current line is too long, add new line
        ss << "\n" << leading_spaces;
    } else {
        // padding between arg and help, same line
        ss << std::string(leading_spaces.size() - ss.tellp(), ' ');
    }
    const auto help_lines = break_str_into_lines(help, n_char_per_line_help);
    for (const auto & line : help_lines) {
        ss << (&line == &help_lines.front() ? "" : leading_spaces) << line << "\n";
    }
    return ss.str();
}

std::vector<std::string> common_arg::get_args() const {
    std::vector<std::string> result;
    for (const auto & arg : args) {
        result.push_back(std::string(arg));
    }
    for (const auto & arg : args_neg) {
        result.push_back(std::string(arg));
    }
    return result;
}

std::vector<std::string> common_arg::get_env() const {
    std::vector<std::string> result;
    if (env) {
        result.push_back(std::string(env));
    }
    if (!args_neg.empty() && env) {
        // for compatibility, we need to add LLAMA_ARG_NO_ variant
        std::string neg_env = env;
        string_replace_all(neg_env, "LLAMA_ARG_", "LLAMA_ARG_NO_");
        result.push_back(neg_env);
    }
    return result;
}

//
// utils
//

// Helper function to parse tensor buffer override strings
static void parse_tensor_buffer_overrides(const std::string & value, std::vector<llama_model_tensor_buft_override> & overrides) {
    ggml_backend_load_all();

    std::map<std::string, ggml_backend_buffer_type_t> buft_list;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        auto * buft = ggml_backend_dev_buffer_type(dev);
        if (buft) {
            buft_list[ggml_backend_buft_name(buft)] = buft;
        }
    }

    for (const auto & override : string_split<std::string>(value, ',')) {
        std::string::size_type pos = override.find('=');
        if (pos == std::string::npos) {
            throw std::invalid_argument("invalid value");
        }
        std::string tensor_name = override.substr(0, pos);
        std::string buffer_type = override.substr(pos + 1);

        // TP<n> is the meta device of --tp-devices group n, which only exists once the model is loaded
        static const std::regex tp_name("TP([0-9]+)");
        std::smatch tp_match;
        if (std::regex_match(buffer_type, tp_match, tp_name) && std::stoi(tp_match[1].str()) < 16) {
            static std::list<std::string> tp_overrides;
            tp_overrides.push_back(tensor_name);
            overrides.push_back({tp_overrides.back().c_str(), llama_tp_group_buft(std::stoi(tp_match[1].str()))});
            continue;
        }

        if (buft_list.find(buffer_type) == buft_list.end()) {
            printf("Available buffer types:\n");
            for (const auto & it : buft_list) {
                printf("  %s\n", ggml_backend_buft_name(it.second));
            }
            printf("  TP0, TP1, .. (groups of --tp-devices)\n");
            throw std::invalid_argument("unknown buffer type");
        }
        // keep strings alive and avoid leaking memory by storing them in a static vector
        static std::list<std::string> buft_overrides;
        buft_overrides.push_back(tensor_name);
        overrides.push_back({buft_overrides.back().c_str(), buft_list.at(buffer_type)});
    }
}

static std::string clean_file_name(const std::string & fname) {
    std::string clean_fname = fname;
    string_replace_all(clean_fname, "\\", "_");
    string_replace_all(clean_fname, "/", "_");
    return clean_fname;
}

struct handle_model_result {
    bool found_mmproj = false;
    common_params_model mmproj;

    bool found_mtp = false;
    common_params_model mtp;

    bool found_preset = false;
    std::string preset_path;
};

const std::vector<ggml_type> kv_cache_types = {
    GGML_TYPE_F32,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
    GGML_TYPE_F8_E4M3,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
};

ggml_type common_parse_kv_cache_type(const std::string & s) {
    for (const auto & type : kv_cache_types) {
        if (ggml_type_name(type) == s) {
            return type;
        }
    }
    return GGML_TYPE_COUNT;
}

static ggml_type kv_cache_type_from_str(const std::string & s) {
    const ggml_type type = common_parse_kv_cache_type(s);
    if (type == GGML_TYPE_COUNT) {
        throw std::runtime_error("Unsupported cache type: " + s);
    }
    return type;
}

static std::string get_all_kv_cache_types() {
    std::ostringstream msg;
    for (const auto & type : kv_cache_types) {
        msg << ggml_type_name(type) << (&type == &kv_cache_types.back() ? "" : ", ");
    }
    return msg.str();
}

static bool parse_bool_value(const std::string & value) {
    if (is_truthy(value)) {
        return true;
    } else if (is_falsey(value)) {
        return false;
    } else {
        throw std::invalid_argument("invalid boolean value");
    }
}

[[noreturn]] static void arg_removed(const std::string & msg) {
    throw std::invalid_argument("the argument has been removed. " + msg);
}

//
// common_models_handler
//

std::string common_get_default_local_path(const std::string & url) {
    auto f = string_split<std::string>(url, '#').front();
    f = string_split<std::string>(f, '?').front();
    return fs_get_cache_file(string_split<std::string>(f, '/').back()).string();
}

static bool spec_types_is_default(const common_params & params) {
    return params.speculative.types == std::vector<enum common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE};
}

common_models_handler common_models_handler_init(const common_params & params, llama_example curr_ex) {
    common_download_hf_plan plan;
    common_download_hf_plan plan_spec;
    common_download_opts opts;

    const bool spec_type_draft_mtp = std::find(params.speculative.types.begin(),
                                        params.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    const bool spec_type_draft_dflash = std::find(params.speculative.types.begin(),
                                           params.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params.speculative.types.end();

    const bool spec_type_draft_dflash2 = std::find(params.speculative.types.begin(),
                                            params.speculative.types.end(),
                                            COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) != params.speculative.types.end();

    const bool spec_type_draft_lilicorr = std::find(params.speculative.types.begin(),
                                             params.speculative.types.end(),
                                             COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) != params.speculative.types.end();

    const bool spec_type_draft_eagle3 = std::find(params.speculative.types.begin(),
                                           params.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3) != params.speculative.types.end();

    const bool spec_type_draft_dspark = std::find(params.speculative.types.begin(),
                                           params.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end();

    // only download mmproj if the current example is using it
    bool use_mmproj = false;
    for (const auto & ex : mmproj_examples) {
        if (curr_ex == ex) {
            use_mmproj = true;
            break;
        }
    }
    if (curr_ex == LLAMA_EXAMPLE_DOWNLOAD) {
        use_mmproj = true;
    }

    opts.bearer_token    = params.hf_token;
    opts.offline         = params.offline;
    opts.download_mtp    = spec_type_draft_mtp;
    opts.download_eagle3 = spec_type_draft_eagle3;
    opts.download_dflash = spec_type_draft_dflash || spec_type_draft_dflash2 || spec_type_draft_lilicorr;
    opts.download_dspark = spec_type_draft_dspark;
    opts.download_mmproj = use_mmproj && !params.no_mmproj
                        && params.mmproj.path.empty() && params.mmproj.url.empty();

    if (!params.model.hf_repo.empty()) {
        plan = common_download_get_hf_plan(params.model, opts);
    }

    if (!params.speculative.draft.mparams.hf_repo.empty()) {
        // without a requested type, discover every sidecar the draft repo ships to infer the type later
        auto opts_spec = opts;
        if (spec_types_is_default(params)) {
            opts_spec.download_mtp    = true;
            opts_spec.download_dflash = true;
            opts_spec.download_eagle3 = true;
            opts_spec.download_dspark = true;
        }
        plan_spec = common_download_get_hf_plan(params.speculative.draft.mparams, opts_spec);
    }

    return common_models_handler{plan, plan_spec, opts};
}

bool common_models_handler_is_preset_repo(const common_models_handler & handler) {
    return !handler.plan.preset.url.empty();
}

static common_download_opts download_opts_for_url(const common_download_opts & opts, const std::string & url) {
    common_download_opts result = opts;
    try {
        const auto hf    = common_http_parse_url(common_get_model_endpoint());
        const auto parts = common_http_parse_url(url);

        if (parts.scheme == hf.scheme &&
            parts.host   == hf.host &&
            parts.port   == hf.port &&
            string_starts_with(result.bearer_token, "hf_")) {
            return result;
        }
    } catch (const std::exception &) {
    }
    result.bearer_token.clear();
    return result;
}

static std::vector<common_download_task> build_url_tasks(const common_params_model & model, common_download_opts opts) {
    opts = download_opts_for_url(opts, model.url);
    auto parts = common_download_get_all_parts(model.url);
    std::vector<common_download_task> tasks;

    // single-part: download straight to model.path if the user gave one (-m), else the cache default
    if (parts.size() == 1) {
        common_download_task task;
        task.url        = parts[0];
        task.local_path = model.path.empty() ? common_get_default_local_path(parts[0]) : model.path;
        task.opts       = opts;
        tasks.push_back(std::move(task));
        return tasks;
    }

    // multi-part: place each part under the user's -m directory (if given), else the cache default
    std::string base_dir;
    if (!model.path.empty()) {
        auto pos = model.path.rfind('/');
        base_dir = pos == std::string::npos ? std::string(".") : model.path.substr(0, pos);
    }

    for (const auto & part : parts) {
        common_download_task task;
        task.url  = part;
        task.opts = opts;

        std::string local = common_get_default_local_path(part);
        if (!base_dir.empty()) {
            auto pos = local.rfind('/');
            std::string name = pos == std::string::npos ? local : local.substr(pos + 1);
            local = base_dir + "/" + name;
        }
        task.local_path = local;
        tasks.push_back(std::move(task));
    }
    return tasks;
}

void common_models_handler_apply(common_models_handler & handler, common_params & params, common_download_callback * callback) {
    std::vector<common_download_task> tasks;

    auto & plan      = handler.plan;
    auto & plan_spec = handler.plan_spec;

    auto opts = handler.opts; // copy
    opts.callback = callback;

    // another process may hold the cache lock during finalization:
    // let the download callback cancel that wait too
    auto finalize = [callback](const hf_cache::hf_file & f) {
        return hf_cache::finalize_file(f, [callback]() {
            return !(callback && callback->is_cancelled());
        });
    };

    // handle plain "url" if needed
    auto handle_url = [&](common_params_model & model) {
        if (!model.url.empty()) {
            if (model.path.empty()) {
                model.path = common_get_default_local_path(model.url);
            }
        }
    };
    handle_url(params.model);
    handle_url(params.mmproj);
    handle_url(params.speculative.draft.mparams);

    // optionally, if docker repo is set, resolve it
    if (!params.model.docker_repo.empty()) {
        params.model.url  = common_docker_resolve_model(params.model.docker_repo);
        params.model.path = common_get_default_local_path(params.model.url);
    }

    // handle plain "url" tasks (non-hf)
    if (!params.model.url.empty()) {
        auto url_tasks = build_url_tasks(params.model, opts);
        // the first part is what gets loaded, so point params.model.path at it
        if (!url_tasks.empty()) {
            std::string first_path = url_tasks.front().local_path;
            url_tasks.front().on_done = [&, first_path]() { params.model.path = first_path; };
        }
        for (auto & task : url_tasks) {
            tasks.push_back(std::move(task));
        }
    }
    if (!params.mmproj.url.empty()) {
        common_download_task task;
        task.url        = params.mmproj.url;
        task.local_path = params.mmproj.path;
        task.opts       = download_opts_for_url(opts, task.url);
        tasks.push_back(task);
    }
    bool had_spec_url = false;
    if (!params.speculative.draft.mparams.url.empty()) {
        common_download_task task;
        task.url        = params.speculative.draft.mparams.url;
        task.local_path = params.speculative.draft.mparams.path;
        task.opts       = download_opts_for_url(opts, task.url);
        tasks.push_back(task);
        had_spec_url = true;
    }

    // handle hf_plan tasks
    auto add_tasks = [&opts, &tasks, &finalize](const hf_cache::hf_files  & model_files,
                                    const hf_cache::hf_file    & primary,
                                    common_params_model        & model) {
        for (size_t i = 0; i < model_files.size(); ++i) {
            auto & model_file = model_files[i];
            bool is_primary = (model_file.path == primary.path);
            tasks.emplace_back(model_file, opts, [&, is_primary]() {
                if (is_primary) {
                    // the primary file is the first split (00001-of), use it as model path
                    model.path = finalize(model_file);
                } else {
                    finalize(model_file);
                }
            });
        }
    };

    // an explicit draft file selection (e.g. -md with -hfd) disables the sidecar resolution of the draft repo
    if (!params.speculative.draft.mparams.hf_file.empty()) {
        plan_spec.mtp    = {};
        plan_spec.dflash = {};
        plan_spec.eagle3 = {};
        plan_spec.dspark = {};
    }

    // infer the speculative type from the sidecar shipped by the draft repo when none is requested
    if (spec_types_is_default(params)) {
        if (!plan_spec.mtp.local_path.empty()) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            plan_spec.dspark = {};
            plan_spec.dflash = {};
            plan_spec.eagle3 = {};
        } else if (!plan_spec.dspark.local_path.empty()) {
            // dspark outranks dflash, its sidecar carries the extra Markov head
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
            plan_spec.dflash = {};
            plan_spec.eagle3 = {};
        } else if (!plan_spec.dflash.local_path.empty()) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
            plan_spec.eagle3 = {};
        } else if (!plan_spec.eagle3.local_path.empty()) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 };
        }
    }

    // infer the speculative type from the draft GGUF metadata when none is requested
    // note: reads only the first split - sharded drafts need an explicit --spec-type
    if (spec_types_is_default(params) && !params.speculative.draft.mparams.path.empty()) {
        const auto types_gguf = common_speculative_types_from_gguf(params.speculative.draft.mparams.path);
        if (!types_gguf.empty()) {
            params.speculative.types = types_gguf;
        }
    }

    // when a sidecar type is requested, the draft repo resolves to its sidecar instead of a full model
    const bool spec_sidecar_found = !plan_spec.mtp.local_path.empty() ||
                                    !plan_spec.dflash.local_path.empty() ||
                                    !plan_spec.eagle3.local_path.empty() ||
                                    !plan_spec.dspark.local_path.empty();
    if (!plan_spec.mtp.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.mtp, opts, [&]() {
            // only use the discovered MTP head when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.mtp);
            } else {
                finalize(plan_spec.mtp);
            }
        });
    }
    if (!plan_spec.dflash.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.dflash, opts, [&]() {
            // only use the discovered DFlash sidecar when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.dflash);
            } else {
                finalize(plan_spec.dflash);
            }
        });
    }
    if (!plan_spec.eagle3.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.eagle3, opts, [&]() {
            // only use the discovered Eagle3 sidecar when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.eagle3);
            } else {
                finalize(plan_spec.eagle3);
            }
        });
    }
    if (!plan_spec.dspark.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan_spec.dspark, opts, [&]() {
            // only use the discovered DSpark sidecar when no draft path is set yet
            if (params.speculative.draft.mparams.path.empty()) {
                params.speculative.draft.mparams.path = finalize(plan_spec.dspark);
            } else {
                finalize(plan_spec.dspark);
            }
        });
    }

    // a wired draft sidecar counts as an explicit draft for the main plan fallback below
    if (spec_sidecar_found) {
        had_spec_url = true;
    }

    // handle plan_spec (e.g. --spec-draft-hf)
    if (!plan_spec.model_files.empty() && !had_spec_url && !spec_sidecar_found) {
        add_tasks(plan_spec.model_files, plan_spec.primary, params.speculative.draft.mparams);
        had_spec_url = true;
    }

    if (!plan.model_files.empty()) {
        add_tasks(plan.model_files, plan.primary, params.model);
    }
    if (!plan.mmproj.local_path.empty()) {
        tasks.emplace_back(plan.mmproj, opts, [&]() {
            params.mmproj.path = finalize(plan.mmproj);
        });
    }
    if (!plan.mtp.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.mtp, opts, [&]() {
            // only fall back to the discovered MTP head when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.mtp);
            } else {
                finalize(plan.mtp);
            }
        });
    }
    if (!plan.dflash.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.dflash, opts, [&]() {
            // only fall back to the discovered DFlash sidecar when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.dflash);
            } else {
                finalize(plan.dflash);
            }
        });
    }
    if (!plan.eagle3.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.eagle3, opts, [&]() {
            // only fall back to the discovered Eagle3 sidecar when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.eagle3);
            } else {
                finalize(plan.eagle3);
            }
        });
    }
    if (!plan.dspark.local_path.empty() && !had_spec_url) {
        tasks.emplace_back(plan.dspark, opts, [&]() {
            // only fall back to the discovered DSpark sidecar when no draft was explicitly provided
            if (params.speculative.draft.mparams.empty()) {
                params.speculative.draft.mparams.path = finalize(plan.dspark);
            } else {
                finalize(plan.dspark);
            }
        });
    }
    if (!plan.preset.local_path.empty()) {
        tasks.emplace_back(plan.preset, opts, [&]() {
            // if HF repo is a preset repo, we simply run server in router mode with the preset.ini file
            params.models_preset_hf = params.model.hf_repo; // only for showing a warning
            params.models_preset    = finalize(plan.preset);
            // clear the model so the server starts in router mode
            params.model.path.clear();
            params.model.hf_repo.clear();
            params.model.docker_repo.clear();
        });
    }

    // run all tasks in parallel
    if (!params.offline) {
        // if duplicated files are found, only download once (but still call on_done for each task)
        std::unordered_map<std::string, common_download_task *> unique_tasks;
        for (auto & task : tasks) {
            auto it = unique_tasks.find(task.local_path);
            if (it == unique_tasks.end()) {
                unique_tasks[task.local_path] = &task;
            }
        }
        std::vector<common_download_task> unique_tasks_vec;
        for (auto & pair : unique_tasks) {
            LOG_DBG("download task: %s -> %s\n", pair.second->url.c_str(), pair.second->local_path.c_str());
            unique_tasks_vec.push_back(*pair.second);
        }
        common_download_run_tasks(unique_tasks_vec);
    }

    // download successful, update params with the downloaded paths
    for (const auto & task : tasks) {
        if (task.on_done) {
            task.on_done();
        }
    }
}

//
// CLI argument parsing functions
//

// one-time move of config.ini out of the old config directory
// its service files stay: a service of an older build may still use them, a new one writes its own
static void migrate_legacy_config(const std::filesystem::path & from, const std::filesystem::path & to) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(from, ec)) {
        return;
    }
    // check symlink_status so a dangling symlink at the destination is not overwritten
    if (fs::exists(fs::symlink_status(to, ec))) {
        return;
    }
    ec.clear();
    common_create_directories(to.parent_path(), ec);
    if (ec) {
        LOG_WRN("failed to create %s: %s\n", to.parent_path().string().c_str(), ec.message().c_str());
        return;
    }
    fs::rename(from, to, ec);
    if (!ec) {
        LOG_INF("moved %s to %s\n", from.string().c_str(), to.string().c_str());
        return;
    }
    // another process starting at the same time may have moved it already
    std::error_code to_ec;
    if (fs::exists(to, to_ec)) {
        return;
    }
    LOG_WRN("failed to move %s to %s: %s\n", from.string().c_str(), to.string().c_str(), ec.message().c_str());
}

// apply config files (if present), a later file overrides an earlier one:
// 1. system-wide: /etc/llama/config.ini (%PROGRAMDATA%\llama\config.ini on windows), after the old llama.cpp folder
// 2. user-level: ${XDG_CONFIG_HOME:-~/.config}/llama/config.ini (%APPDATA%\llama\config.ini on windows)
static void common_params_apply_system_config(common_params & params, llama_example ex) {
    std::vector<std::filesystem::path> paths;

#if defined(_WIN32)
    const std::filesystem::path program_data = common_get_env("PROGRAMDATA");
    if (!program_data.empty()) {
        paths.push_back(program_data / "llama.cpp" / "config.ini");
        paths.push_back(program_data / "llama" / "config.ini");
    }
#else
    paths.push_back("/etc/llama.cpp/config.ini");
    paths.push_back("/etc/llama/config.ini");
#endif

    try {
        const std::filesystem::path legacy = fs_get_legacy_config_directory() / "config.ini";
        const std::filesystem::path user   = fs_get_config_directory() / "config.ini";
        migrate_legacy_config(legacy, user);
        std::error_code ec;
        if (std::filesystem::exists(user, ec)) {
            paths.push_back(user);
        } else if (std::filesystem::exists(legacy, ec)) {
            // fallback if the move failed (e.g. read-only mount or cross-device rename)
            paths.push_back(legacy);
        }
    } catch (const std::exception & e) {
        LOG_DBG("cannot read user-level config file, skipping: %s\n", e.what());
    }

    std::vector<std::filesystem::path> found;
    for (const auto & path : paths) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) {
            found.push_back(path);
        }
    }
    if (found.empty()) {
        return;
    }

    common_preset_context ctx(ex);
    ctx.ignore_unknown_keys = true; // the same config file is shared by all programs
    for (const auto & path : found) {
        LOG_INF("using config file: %s\n", path.string().c_str());
        common_preset global;
        common_presets presets = ctx.load_from_ini(path, global);
        global.apply_to_params(params);
        auto it = presets.find(COMMON_PRESET_DEFAULT_NAME);
        if (it != presets.end()) {
            it->second.apply_to_params(params);
        }
    }
}

static bool common_params_parse_ex(int argc, char ** argv, common_params_context & ctx_arg) {
    common_params & params = ctx_arg.params;

    // setup log directly from params.verbosity: see tools/cli/cli.cpp
    common_log_set_verbosity_thold(params.verbosity);

    // config file applies first, so env variables and CLI arguments override it
    common_params_apply_system_config(params, ctx_arg.ex);

    std::unordered_map<std::string, std::pair<common_arg *, bool>> arg_to_options;
    for (auto & opt : ctx_arg.options) {
        for (const auto & arg : opt.args) {
            arg_to_options[arg] = {&opt, /* is_positive */ true};
        }
        for (const auto & arg : opt.args_neg) {
            arg_to_options[arg] = {&opt, /* is_positive */ false};
        }
    }

    // handle environment variables
    for (auto & opt : ctx_arg.options) {
        std::string value;
        if (opt.get_value_from_env(value)) {
            try {
                if (opt.handler_void && is_truthy(value)) {
                    opt.handler_void(params);
                }
                if (opt.handler_int) {
                    opt.handler_int(params, std::stoi(value));
                }
                if (opt.handler_bool) {
                    opt.handler_bool(params, parse_bool_value(value));
                }
                if (opt.handler_string) {
                    opt.handler_string(params, value);
                    continue;
                }
            } catch (std::exception & e) {
                throw std::invalid_argument(string_format(
                    "error while handling environment variable \"%s\": %s\n\n", opt.env, e.what()));
            }
        }
    }

    // handle command line arguments
    auto check_arg = [&](int i) {
        if (i+1 >= argc) {
            throw std::invalid_argument("expected value for argument");
        }
    };

    auto parse_cli_args = [&]() {
        std::set<std::string> seen_args;

        for (int i = 1; i < argc; i++) {
            const std::string arg_prefix = "--";

            std::string arg = argv[i];
            if (arg.compare(0, arg_prefix.size(), arg_prefix) == 0) {
                std::replace(arg.begin(), arg.end(), '_', '-');
            }
            if (arg_to_options.find(arg) == arg_to_options.end()) {
                throw std::invalid_argument(string_format("error: invalid argument: %s", arg.c_str()));
            }
            if (!seen_args.insert(arg).second) {
                const bool skip = (arg == "--spec-type");

                if (!skip) {
                    LOG_WRN("DEPRECATED: argument '%s' specified multiple times, use comma-separated values instead (only last value will be used)\n", arg.c_str());
                }
            }
            auto & tmp = arg_to_options[arg];
            auto opt = *tmp.first;
            bool is_positive = tmp.second;
            if (opt.has_value_from_env()) {
                fprintf(stderr, "warn: %s environment variable is set, but will be overwritten by command line argument %s\n", opt.env, arg.c_str());
            }
            try {
                if (opt.handler_void) {
                    opt.handler_void(params);
                    continue;
                }
                if (opt.handler_bool) {
                    opt.handler_bool(params, is_positive);
                    continue;
                }

                // arg with single value
                check_arg(i);
                std::string val = argv[++i];
                if (opt.handler_int) {
                    opt.handler_int(params, std::stoi(val));
                    continue;
                }
                if (opt.handler_string) {
                    opt.handler_string(params, val);
                    continue;
                }

                // arg with 2 values
                check_arg(i);
                std::string val2 = argv[++i];
                if (opt.handler_str_str) {
                    opt.handler_str_str(params, val, val2);
                    continue;
                }
            } catch (std::exception & e) {
                throw std::invalid_argument(string_format(
                    "error while handling argument \"%s\": %s\n\n"
                    "usage:\n%s\n\nto show complete usage, run with -h",
                    arg.c_str(), e.what(), opt.to_string().c_str()));
            }
        }
    };

    // parse all CLI args now, so that -hf is available below for remote preset resolution
    parse_cli_args();

    postprocess_cpu_params(params.cpuparams,       nullptr);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);

    postprocess_cpu_params(params.speculative.draft.cpuparams,       &params.cpuparams);
    postprocess_cpu_params(params.speculative.draft.cpuparams_batch, &params.cpuparams_batch);

    // default the mmproj device to the global device selection if not set explicitly with -mmdev
    if (params.mmproj_use_gpu && params.mmproj_device == nullptr && !params.devices.empty()) {
        params.mmproj_device = params.devices.front();
        params.mmproj_use_gpu = params.mmproj_device != nullptr;
    }

    if (params.prompt_cache_all && (params.interactive || params.interactive_first)) {
        throw std::invalid_argument("error: --prompt-cache-all not supported in interactive mode yet\n");
    }

    if (params.sampling.ignore_eos && !common_grammar_value(params.sampling.grammar).empty()) {
        throw std::invalid_argument("error: --ignore-eos is not supported with --grammar or --json-schema\n");
    }

    const bool skip_model_download =
        // server will call common_params_handle_models() later, so we skip it here
        ctx_arg.ex == LLAMA_EXAMPLE_SERVER ||
        // download calls common_params_handle_models() itself and prints the paths
        ctx_arg.ex == LLAMA_EXAMPLE_DOWNLOAD ||
        // export_graph_ops loads only metadata
        ctx_arg.ex == LLAMA_EXAMPLE_EXPORT_GRAPH_OPS;

    if (!skip_model_download) {
        // handle model and download
        common_models_handler handler = common_models_handler_init(params, ctx_arg.ex);
        common_models_handler_apply(handler, params);

        // model is required (except for server)
        // TODO @ngxson : maybe show a list of available models in CLI in this case
        bool can_skip_model = params.usage || params.completion || !params.server_base.empty();
        if (!can_skip_model && params.model.path.empty()) {
            throw std::invalid_argument("error: --model or -hf is required\n");
        }
    }

    if (params.escape) {
        string_process_escapes(params.prompt);
        string_process_escapes(params.input_prefix);
        string_process_escapes(params.input_suffix);
        for (auto & antiprompt : params.antiprompt) {
            string_process_escapes(antiprompt);
        }
        for (auto & seq_breaker : params.sampling.dry_sequence_breakers) {
            string_process_escapes(seq_breaker);
        }
    }

    if (!params.kv_overrides.empty()) {
        params.kv_overrides.emplace_back();
        params.kv_overrides.back().key[0] = 0;
    }

    const bool mcp_enabled = !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty();
    if ((!params.server_tools.empty() || mcp_enabled || params.ui_mcp_proxy) && !params.cors_origins_explicit) {
        LOG_WRN("server tools, MCP servers or MCP proxy are enabled, using localhost as default CORS origin (change via --cors-origins)\n");
        params.cors_origins = "localhost";
    }

    // pad tensor_buft_overrides for llama_params_fit:
    const size_t ntbo = llama_max_tensor_buft_overrides();
    while (params.tensor_buft_overrides.size() < ntbo) {
        params.tensor_buft_overrides.push_back({nullptr, nullptr});
    }

    if (!params.speculative.draft.tensor_buft_overrides.empty()) {
        params.speculative.draft.tensor_buft_overrides.push_back({nullptr, nullptr});
    }

    if (!params.chat_template.empty() && !common_chat_verify_template(params.chat_template, params.use_jinja)) {
        throw std::runtime_error(string_format(
            "error: the supplied chat template is not supported: %s%s\n",
            params.chat_template.c_str(),
            params.use_jinja ? "" : "\nnote: llama.cpp was started without --jinja, we only support commonly used templates"
        ));
    }

    // if the preserve_reasoning kwarg was not specified explicitly, enable it by default
    if (!params.default_template_kwargs.count("preserve_reasoning")) {
        params.default_template_kwargs["preserve_reasoning"] = "true";
    }

    return true;
}

static void common_params_print_usage(common_params_context & ctx_arg) {
    auto print_options = [](std::vector<common_arg *> & options) {
        for (common_arg * opt : options) {
            printf("%s", opt->to_string().c_str());
        }
    };

    std::vector<common_arg *> common_options;
    std::vector<common_arg *> sampling_options;
    std::vector<common_arg *> spec_options;
    std::vector<common_arg *> specific_options;
    for (auto & opt : ctx_arg.options) {
        // in case multiple LLAMA_EXAMPLE_* are set, we prioritize the LLAMA_EXAMPLE_* matching current example
        if (opt.is_sampling) {
            sampling_options.push_back(&opt);
        } else if (opt.is_spec) {
            spec_options.push_back(&opt);
        } else if (opt.in_example(ctx_arg.ex)) {
            specific_options.push_back(&opt);
        } else {
            common_options.push_back(&opt);
        }
    }
    bool first = true;
    auto print_section = [&](const char * header, std::vector<common_arg *> & options) {
        if (options.empty()) {
            return;
        }
        printf("%s----- %s -----\n\n", first ? "" : "\n\n", header);
        first = false;
        print_options(options);
    };
    print_section("common params",           common_options);
    print_section("sampling params",         sampling_options);
    print_section("speculative params",      spec_options);
    print_section("example-specific params", specific_options);
}

static void common_params_print_completion(common_params_context & ctx_arg) {
    std::vector<common_arg *> common_options;
    std::vector<common_arg *> sampling_options;
    std::vector<common_arg *> spec_options;
    std::vector<common_arg *> specific_options;

    for (auto & opt : ctx_arg.options) {
        if (opt.is_sampling) {
            sampling_options.push_back(&opt);
        } else if (opt.is_spec) {
            spec_options.push_back(&opt);
        } else if (opt.in_example(ctx_arg.ex)) {
            specific_options.push_back(&opt);
        } else {
            common_options.push_back(&opt);
        }
    }

    printf("_llama_completions() {\n");
    printf("    local cur prev opts\n");
    printf("    COMPREPLY=()\n");
    printf("    cur=\"${COMP_WORDS[COMP_CWORD]}\"\n");
    printf("    prev=\"${COMP_WORDS[COMP_CWORD-1]}\"\n\n");

    printf("    opts=\"");
    auto print_options = [](const std::vector<common_arg *> & options) {
        for (const common_arg * opt : options) {
            for (const char * arg : opt->args) {
                printf("%s ", arg);
            }
        }
    };

    print_options(common_options);
    print_options(sampling_options);
    print_options(spec_options);
    print_options(specific_options);
    printf("\"\n\n");

    printf("    case \"$prev\" in\n");
    printf("        --model|-m)\n");
    printf("            COMPREPLY=( $(compgen -f -X '!*.gguf' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("        --grammar-file)\n");
    printf("            COMPREPLY=( $(compgen -f -X '!*.gbnf' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("        --chat-template-file)\n");
    printf("            COMPREPLY=( $(compgen -f -X '!*.jinja' -- \"$cur\") $(compgen -d -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("        *)\n");
    printf("            COMPREPLY=( $(compgen -W \"${opts}\" -- \"$cur\") )\n");
    printf("            return 0\n");
    printf("            ;;\n");
    printf("    esac\n");
    printf("}\n\n");

    std::set<std::string> executables = {
        "llama-batched",
        "llama-batched-bench",
        "llama-bench",
        "llama-cli",
        "llama-completion",
        "llama-convert-llama2c-to-ggml",
        "llama-cvector-generator",
        "llama-debug",
        "llama-diffusion-cli",
        "llama-embedding",
        "llama-eval-callback",
        "llama-export-lora",
        "llama-finetune",
        "llama-fit-params",
        "llama-gemma3-cli",
        "llama-gen-docs",
        "llama-gguf",
        "llama-gguf-hash",
        "llama-gguf-split",
        "llama-idle",
        "llama-imatrix",
        "llama-llava-cli",
        "llama-lookahead",
        "llama-lookup",
        "llama-lookup-create",
        "llama-lookup-merge",
        "llama-lookup-stats",
        "llama-minicpmv-cli",
        "llama-mtmd-cli",
        "llama-parallel",
        "llama-passkey",
        "llama-perplexity",
        "llama-q8dot",
        "llama-quantize",
        "llama-qwen2vl-cli",
        "llama-retrieval",
        "llama-save-load-state",
        "llama-server",
        "llama-simple",
        "llama-simple-chat",
        "llama-speculative",
        "llama-speculative-simple",
        "llama-tokenize",
        "llama-tts",
        "llama-vdot"
    };

    for (const auto& exe : executables) {
        printf("complete -F _llama_completions %s\n", exe.c_str());
    }
}

static std::vector<ggml_backend_dev_t> parse_device_list(const std::string & value) {
    std::vector<ggml_backend_dev_t> devices;
    auto dev_names = string_split<std::string>(value, ',');
    if (dev_names.empty()) {
        throw std::invalid_argument("no devices specified");
    }
    if (dev_names.size() == 1 && dev_names[0] == "none") {
        devices.push_back(nullptr);
    } else {
        ggml_backend_load_all();
        for (const auto & device : dev_names) {
            auto * dev = ggml_backend_dev_by_name(device.c_str());
            if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                throw std::invalid_argument(string_format("invalid device: %s", device.c_str()));
            }
            devices.push_back(dev);
        }
        devices.push_back(nullptr);
    }
    return devices;
}

void common_print_available_devices() {
    constexpr size_t MiB = 1024 * 1024;
    std::vector<ggml_backend_dev_t> devices;

    ggml_backend_load_all();

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            devices.push_back(dev);
        }
    }
    printf("Available devices:\n");

    if (devices.empty()) {
        printf("  (none)\n");
        return;
    }
    for (auto * dev : devices) {
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / MiB, free / MiB);
    }
}

static void add_rpc_devices(const std::string & servers) {
    auto rpc_servers = string_split<std::string>(servers, ',');
    if (rpc_servers.empty()) {
        throw std::invalid_argument("no RPC servers specified");
    }
    ggml_backend_load_all();
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (!rpc_reg) {
        throw std::invalid_argument("failed to find RPC backend");
    }
    typedef ggml_backend_reg_t (*ggml_backend_rpc_add_server_t)(const char * endpoint);
    ggml_backend_rpc_add_server_t ggml_backend_rpc_add_server_fn = (ggml_backend_rpc_add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (!ggml_backend_rpc_add_server_fn) {
        throw std::invalid_argument("failed to find RPC add server function");
    }
    for (const auto & server : rpc_servers) {
        auto reg = ggml_backend_rpc_add_server_fn(server.c_str());
        ggml_backend_register(reg);
    }
}

bool common_params_to_map(int argc, char ** argv, llama_example ex, std::map<common_arg, std::string> & out_map) {
    common_params dummy_params;
    common_params_context ctx_arg = common_params_parser_init(dummy_params, ex, nullptr);

    std::unordered_map<std::string, common_arg *> arg_to_options;
    for (auto & opt : ctx_arg.options) {
        for (const auto & arg : opt.args) {
            arg_to_options[arg] = &opt;
        }
        for (const auto & arg : opt.args_neg) {
            arg_to_options[arg] = &opt;
        }
    }

    // TODO @ngxson : find a way to deduplicate this code

    // handle command line arguments
    auto check_arg = [&](int i) {
        if (i+1 >= argc) {
            throw std::invalid_argument("expected value for argument");
        }
    };

    std::set<std::string> seen_args;

    for (int i = 1; i < argc; i++) {
        const std::string arg_prefix = "--";

        std::string arg = argv[i];
        if (arg.compare(0, arg_prefix.size(), arg_prefix) == 0) {
            std::replace(arg.begin(), arg.end(), '_', '-');
        }
        if (arg_to_options.find(arg) == arg_to_options.end()) {
            throw std::invalid_argument(string_format("error: invalid argument: %s", arg.c_str()));
        }
        if (!seen_args.insert(arg).second) {
            const bool skip = (arg == "--spec-type");

            if (!skip) {
                LOG_WRN("DEPRECATED: argument '%s' specified multiple times, use comma-separated values instead (only last value will be used)\n", arg.c_str());
            }
        }
        auto opt = *arg_to_options[arg];
        std::string val;
        if (opt.value_hint == nullptr && opt.value_hint_2 == nullptr) {
            // bool arg (need to reverse the meaning for negative args)
            bool is_neg = std::find(opt.args_neg.begin(), opt.args_neg.end(), arg) != opt.args_neg.end();
            val = is_neg ? "0" : "1";
        }
        if (opt.value_hint != nullptr) {
            // arg with single value
            check_arg(i);
            val = argv[++i];
        }
        if (opt.value_hint_2 != nullptr) {
            // TODO: support arg with 2 values
            throw std::invalid_argument("error: argument with 2 values is not yet supported\n");
        }
        out_map[opt] = val;
    }

    return true;
}


// the fork's cache-tier flags and env vars before they moved under cache-tier-: an old spelling is refused
// with its new name, so a launcher that was not migrated cannot run with the option silently dropped
static const std::pair<const char *, const char *> common_cache_tier_renamed_flags[] = {
    { "--cache-active-seconds", "--cache-tier-active-seconds" },
    { "--cache-batch-active-s", "--cache-tier-batch-active-s" },
    { "--cache-batch-drop", "--cache-tier-batch-drop" },
    { "--cache-carry-ckpt-trail", "--cache-tier-carry-ckpt-trail" },
    { "--cache-chunk-tokens", "--cache-tier-chunk-tokens" },
    { "--cache-ckpt-interval-names", "--cache-tier-ckpt-interval-names" },
    { "--cache-ckpt-tokens", "--cache-tier-ckpt-tokens" },
    { "--cache-ckpt-trail-keep", "--cache-tier-ckpt-trail-keep" },
    { "--cache-covered-release", "--cache-tier-covered-release" },
    { "--cache-degrade-keep-draft", "--cache-tier-degrade-keep-draft" },
    { "--cache-dir", "--cache-tier-dir" },
    { "--cache-disk-batch-interval-s", "--cache-tier-disk-batch-interval-s" },
    { "--cache-disk-batch-shutdown", "--cache-tier-disk-batch-shutdown" },
    { "--cache-disk-direct", "--cache-tier-disk-direct" },
    { "--cache-disk-interval-s", "--cache-tier-disk-interval-s" },
    { "--cache-disk-mib-per-s", "--cache-tier-disk-mib-per-s" },
    { "--cache-disk-peer", "--cache-tier-disk-peer" },
    { "--cache-group-tokens", "--cache-tier-group-tokens" },
    { "--cache-hold-tip", "--cache-tier-hold-tip" },
    { "--cache-idle-write-seconds", "--cache-tier-idle-write-seconds" },
    { "--cache-model-key", "--cache-tier-model-key" },
    { "--cache-near-superseded", "--cache-tier-near-superseded" },
    { "--cache-near-superseded-min-tokens", "--cache-tier-near-superseded-min-tokens" },
    { "--cache-near-superseded-report", "--cache-tier-near-superseded-report" },
    { "--cache-peer-alt", "--cache-tier-peer-alt" },
    { "--cache-peer-ckpt", "--cache-tier-peer-ckpt" },
    { "--cache-peer-ckpt-lcp", "--cache-tier-peer-ckpt-lcp" },
    { "--cache-peer-fallback", "--cache-tier-peer-fallback" },
    { "--cache-peer-forward", "--cache-tier-peer-forward" },
    { "--cache-peer-forward-batch-mib", "--cache-tier-peer-forward-batch-mib" },
    { "--cache-peer-mbps", "--cache-tier-peer-mbps" },
    { "--cache-peer-refresh-ms", "--cache-tier-peer-refresh-ms" },
    { "--cache-peer-streams", "--cache-tier-peer-streams" },
    { "--cache-read-workers", "--cache-tier-read-workers" },
    { "--cache-peer-index-mib", "--cache-tier-peer-index-mib" },
    { "--cache-own-index-mib", "--cache-tier-own-index-mib" },
    { "--cache-peer-url", "--cache-tier-peer-url" },
    { "--cache-peer-whole", "--cache-tier-peer-whole" },
    { "--cache-pin-preamble", "--cache-tier-pin-preamble" },
    { "--cache-ram-first", "--cache-tier-ram-first" },
    { "--cache-ram-min-free-mib", "--cache-tier-ram-min-free-mib" },
    { "--cache-reap-seconds", "--cache-tier-reap-seconds" },
    { "--cache-record-at-tip", "--cache-tier-record-at-tip" },
    { "--cache-record-shape", "--cache-tier-record-shape" },
    { "--cache-record-tokens", "--cache-tier-record-tokens" },
    { "--cache-respell", "--cache-tier-respell" },
    { "--cache-respell-control", "--cache-tier-respell-control" },
    { "--cache-restore-ckpt-lcp", "--cache-tier-restore-ckpt-lcp" },
    { "--cache-restore-min-tokens", "--cache-tier-restore-min-tokens" },
    { "--cache-restore-unit-mib", "--cache-tier-restore-unit-mib" },
    { "--cache-serve", "--cache-tier-serve" },
    { "--cache-serve-advertise", "--cache-tier-serve-advertise" },
    { "--cache-serve-ingest", "--cache-tier-serve-ingest" },
    { "--cache-shed-unwritten-ckpt", "--cache-tier-shed-unwritten-ckpt" },
    { "--cache-spill-checkpoint-mib", "--cache-tier-spill-checkpoint-mib" },
    { "--cache-spill-grouped", "--cache-tier-spill-grouped" },
    { "--cache-spill-seconds", "--cache-tier-spill-seconds" },
    { "--cache-stage-mib", "--cache-tier-stage-mib" },
    { "--cache-stale-key-seconds", "--cache-tier-stale-key-seconds" },
    { "--cache-state-dtype", "--cache-tier-state-dtype" },
    { "--cache-tip-budget-mib", "--cache-tier-tip-budget-mib" },
    { "--cache-tip-idle-s", "--cache-tier-tip-idle-s" },
    { "--cache-tip-mib-per-token", "--cache-tier-tip-mib-per-token" },
    { "--cache-tip-records", "--cache-tier-tip-records" },
    { "--cache-tip-window-s", "--cache-tier-tip-window-s" },
    { "--cache-wire-zstd", "--cache-tier-wire-zstd" },
    { "--cache-write-at-reply-end", "--cache-tier-write-at-reply-end" },
    { "--cache-wt-delay", "--cache-tier-wt-delay" },
    { "--cache-wt-permit-mib", "--cache-tier-wt-permit-mib" },
    { "--cache-wt-stage-mib", "--cache-tier-wt-stage-mib" },
    { "--cache-wt-tokens", "--cache-tier-wt-tokens" },
    { "--cache-wt-trail-keep", "--cache-tier-wt-trail-keep" },
    { "--no-cache-batch-drop", "--no-cache-tier-batch-drop" },
    { "--no-cache-carry-ckpt-trail", "--no-cache-tier-carry-ckpt-trail" },
    { "--no-cache-ckpt-interval-names", "--no-cache-tier-ckpt-interval-names" },
    { "--no-cache-covered-release", "--no-cache-tier-covered-release" },
    { "--no-cache-degrade-keep-draft", "--no-cache-tier-degrade-keep-draft" },
    { "--no-cache-disk-batch-shutdown", "--no-cache-tier-disk-batch-shutdown" },
    { "--no-cache-disk-direct", "--no-cache-tier-disk-direct" },
    { "--no-cache-hold-tip", "--no-cache-tier-hold-tip" },
    { "--no-cache-near-superseded-report", "--no-cache-tier-near-superseded-report" },
    { "--no-cache-pin-preamble", "--no-cache-tier-pin-preamble" },
    { "--no-cache-ram-first", "--no-cache-tier-ram-first" },
    { "--no-cache-record-at-tip", "--no-cache-tier-record-at-tip" },
    { "--no-cache-respell", "--no-cache-tier-respell" },
    { "--no-cache-respell-control", "--no-cache-tier-respell-control" },
    { "--no-cache-restore-ckpt-lcp", "--no-cache-tier-restore-ckpt-lcp" },
    { "--no-cache-shed-unwritten-ckpt", "--no-cache-tier-shed-unwritten-ckpt" },
    { "--no-cache-spill-grouped", "--no-cache-tier-spill-grouped" },
};
static const std::pair<const char *, const char *> common_cache_tier_renamed_envs[] = {
    { "LLAMA_ARG_CACHE_ACTIVE_SECONDS", "LLAMA_ARG_CACHE_TIER_ACTIVE_SECONDS" },
    { "LLAMA_ARG_CACHE_BATCH_ACTIVE_S", "LLAMA_ARG_CACHE_TIER_BATCH_ACTIVE_S" },
    { "LLAMA_ARG_CACHE_BATCH_DROP", "LLAMA_ARG_CACHE_TIER_BATCH_DROP" },
    { "LLAMA_ARG_CACHE_CARRY_CKPT_TRAIL", "LLAMA_ARG_CACHE_TIER_CARRY_CKPT_TRAIL" },
    { "LLAMA_ARG_CACHE_CHUNK_TOKENS", "LLAMA_ARG_CACHE_TIER_CHUNK_TOKENS" },
    { "LLAMA_ARG_CACHE_CKPT_INTERVAL_NAMES", "LLAMA_ARG_CACHE_TIER_CKPT_INTERVAL_NAMES" },
    { "LLAMA_ARG_CACHE_CKPT_TOKENS", "LLAMA_ARG_CACHE_TIER_CKPT_TOKENS" },
    { "LLAMA_ARG_CACHE_CKPT_TRAIL_KEEP", "LLAMA_ARG_CACHE_TIER_CKPT_TRAIL_KEEP" },
    { "LLAMA_ARG_CACHE_COVERED_RELEASE", "LLAMA_ARG_CACHE_TIER_COVERED_RELEASE" },
    { "LLAMA_ARG_CACHE_DEGRADE_KEEP_DRAFT", "LLAMA_ARG_CACHE_TIER_DEGRADE_KEEP_DRAFT" },
    { "LLAMA_ARG_CACHE_DISK_BATCH_INTERVAL_S", "LLAMA_ARG_CACHE_TIER_DISK_BATCH_INTERVAL_S" },
    { "LLAMA_ARG_CACHE_DISK_BATCH_SHUTDOWN", "LLAMA_ARG_CACHE_TIER_DISK_BATCH_SHUTDOWN" },
    { "LLAMA_ARG_CACHE_DISK_DIRECT", "LLAMA_ARG_CACHE_TIER_DISK_DIRECT" },
    { "LLAMA_ARG_CACHE_DISK_INTERVAL_S", "LLAMA_ARG_CACHE_TIER_DISK_INTERVAL_S" },
    { "LLAMA_ARG_CACHE_DISK_MIB_PER_S", "LLAMA_ARG_CACHE_TIER_DISK_MIB_PER_S" },
    { "LLAMA_ARG_CACHE_GROUP_TOKENS", "LLAMA_ARG_CACHE_TIER_GROUP_TOKENS" },
    { "LLAMA_ARG_CACHE_HOLD_TIP", "LLAMA_ARG_CACHE_TIER_HOLD_TIP" },
    { "LLAMA_ARG_CACHE_IDLE_WRITE_SECONDS", "LLAMA_ARG_CACHE_TIER_IDLE_WRITE_SECONDS" },
    { "LLAMA_ARG_CACHE_MODEL_KEY", "LLAMA_ARG_CACHE_TIER_MODEL_KEY" },
    { "LLAMA_ARG_CACHE_NEAR_SUPERSEDED", "LLAMA_ARG_CACHE_TIER_NEAR_SUPERSEDED" },
    { "LLAMA_ARG_CACHE_NEAR_SUPERSEDED_MIN_TOKENS", "LLAMA_ARG_CACHE_TIER_NEAR_SUPERSEDED_MIN_TOKENS" },
    { "LLAMA_ARG_CACHE_NEAR_SUPERSEDED_REPORT", "LLAMA_ARG_CACHE_TIER_NEAR_SUPERSEDED_REPORT" },
    { "LLAMA_ARG_CACHE_PEER_REFRESH_MS", "LLAMA_ARG_CACHE_TIER_PEER_REFRESH_MS" },
    { "LLAMA_ARG_CACHE_PEER_WHOLE", "LLAMA_ARG_CACHE_TIER_PEER_WHOLE" },
    { "LLAMA_ARG_CACHE_PIN_PREAMBLE", "LLAMA_ARG_CACHE_TIER_PIN_PREAMBLE" },
    { "LLAMA_ARG_CACHE_RAM_FIRST", "LLAMA_ARG_CACHE_TIER_RAM_FIRST" },
    { "LLAMA_ARG_CACHE_RAM_MIN_FREE_MIB", "LLAMA_ARG_CACHE_TIER_RAM_MIN_FREE_MIB" },
    { "LLAMA_ARG_CACHE_REAP_SECONDS", "LLAMA_ARG_CACHE_TIER_REAP_SECONDS" },
    { "LLAMA_ARG_CACHE_RECORD_AT_TIP", "LLAMA_ARG_CACHE_TIER_RECORD_AT_TIP" },
    { "LLAMA_ARG_CACHE_RECORD_SHAPE", "LLAMA_ARG_CACHE_TIER_RECORD_SHAPE" },
    { "LLAMA_ARG_CACHE_RECORD_TOKENS", "LLAMA_ARG_CACHE_TIER_RECORD_TOKENS" },
    { "LLAMA_ARG_CACHE_RESPELL", "LLAMA_ARG_CACHE_TIER_RESPELL" },
    { "LLAMA_ARG_CACHE_RESPELL_CONTROL", "LLAMA_ARG_CACHE_TIER_RESPELL_CONTROL" },
    { "LLAMA_ARG_CACHE_RESTORE_CKPT_LCP", "LLAMA_ARG_CACHE_TIER_RESTORE_CKPT_LCP" },
    { "LLAMA_ARG_CACHE_RESTORE_MIN_TOKENS", "LLAMA_ARG_CACHE_TIER_RESTORE_MIN_TOKENS" },
    { "LLAMA_ARG_CACHE_RESTORE_UNIT_MIB", "LLAMA_ARG_CACHE_TIER_RESTORE_UNIT_MIB" },
    { "LLAMA_ARG_CACHE_SHED_UNWRITTEN_CKPT", "LLAMA_ARG_CACHE_TIER_SHED_UNWRITTEN_CKPT" },
    { "LLAMA_ARG_CACHE_SPILL_CHECKPOINT_MIB", "LLAMA_ARG_CACHE_TIER_SPILL_CHECKPOINT_MIB" },
    { "LLAMA_ARG_CACHE_SPILL_GROUPED", "LLAMA_ARG_CACHE_TIER_SPILL_GROUPED" },
    { "LLAMA_ARG_CACHE_SPILL_SECONDS", "LLAMA_ARG_CACHE_TIER_SPILL_SECONDS" },
    { "LLAMA_ARG_CACHE_STAGE_MIB", "LLAMA_ARG_CACHE_TIER_STAGE_MIB" },
    { "LLAMA_ARG_CACHE_STALE_KEY_SECONDS", "LLAMA_ARG_CACHE_TIER_STALE_KEY_SECONDS" },
    { "LLAMA_ARG_CACHE_STATE_DTYPE", "LLAMA_ARG_CACHE_TIER_STATE_DTYPE" },
    { "LLAMA_ARG_CACHE_WRITE_AT_REPLY_END", "LLAMA_ARG_CACHE_TIER_WRITE_AT_REPLY_END" },
    { "LLAMA_ARG_CACHE_WT_DELAY", "LLAMA_ARG_CACHE_TIER_WT_DELAY" },
    { "LLAMA_ARG_CACHE_WT_PERMIT_MIB", "LLAMA_ARG_CACHE_TIER_WT_PERMIT_MIB" },
    { "LLAMA_ARG_CACHE_WT_STAGE_MIB", "LLAMA_ARG_CACHE_TIER_WT_STAGE_MIB" },
    { "LLAMA_ARG_CACHE_WT_TOKENS", "LLAMA_ARG_CACHE_TIER_WT_TOKENS" },
    { "LLAMA_ARG_CACHE_WT_TRAIL_KEEP", "LLAMA_ARG_CACHE_TIER_WT_TRAIL_KEEP" },
};

static void common_cache_tier_check_renamed(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const std::string name = a.substr(0, a.find('='));
        for (const auto & [old_name, new_name] : common_cache_tier_renamed_flags) {
            if (name == old_name) {
                throw std::invalid_argument(string_format("%s was renamed to %s", old_name, new_name));
            }
        }
    }
    // --cache-disk is upstream's disk cache directory now; a number there is the fork's old MiB budget
    const auto is_number = [](const std::string & v) {
        return !v.empty() && v.find_first_not_of("-0123456789") == std::string::npos;
    };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        std::string v;
        if ((a == "--cache-disk" || a == "-cdisk") && i + 1 < argc) {
            v = argv[i + 1];
        } else if (a.rfind("--cache-disk=", 0) == 0) {
            v = a.substr(strlen("--cache-disk="));
        }
        if (is_number(v)) {
            throw std::invalid_argument("--cache-disk " + v + ": the cache tier's disk budget in MiB is --cache-tier-disk-mib");
        }
    }
    if (const char * v = getenv("LLAMA_ARG_CACHE_DISK"); v != nullptr && is_number(v)) {
        throw std::invalid_argument(std::string("LLAMA_ARG_CACHE_DISK=") + v + ": the cache tier's disk budget in MiB is LLAMA_ARG_CACHE_TIER_DISK_MIB");
    }
    for (const auto & [old_name, new_name] : common_cache_tier_renamed_envs) {
        if (getenv(old_name) != nullptr) {
            throw std::invalid_argument(string_format("environment variable %s was renamed to %s", old_name, new_name));
        }
    }
}

bool common_params_parse(int argc, char ** argv, common_params & params, llama_example ex, void(*print_usage)(int, char **)) {
    auto ctx_arg = common_params_parser_init(params, ex, print_usage);
    const common_params params_org = ctx_arg.params; // the example can modify the default params

    try {
        common_cache_tier_check_renamed(argc, argv);
        if (!common_params_parse_ex(argc, argv, ctx_arg)) {
            ctx_arg.params = params_org;
            return false;
        }
        if (ctx_arg.params.usage) {
            common_params_print_usage(ctx_arg);
            if (ctx_arg.print_usage) {
                ctx_arg.print_usage(argc, argv);
            }
            common_log_flush(common_log_main());
            exit(0);
        }
        if (ctx_arg.params.completion) {
            common_params_print_completion(ctx_arg);
            exit(0);
        }
        params.lr.init();
    } catch (const std::invalid_argument & ex) {
        fprintf(stderr, "%s\n", ex.what());
        ctx_arg.params = params_org;
        return false;
    } catch (std::exception & ex) {
        fprintf(stderr, "%s\n", ex.what());
        exit(1); // for other exceptions, we exit with status code 1
    }

    return true;
}

static std::string list_builtin_chat_templates() {
    std::vector<const char *> supported_tmpl;
    int32_t res = llama_chat_builtin_templates(nullptr, 0);
    supported_tmpl.resize(res);
    res = llama_chat_builtin_templates(supported_tmpl.data(), supported_tmpl.size());
    std::ostringstream msg;
    for (auto & tmpl : supported_tmpl) {
        msg << tmpl << (&tmpl == &supported_tmpl.back() ? "" : ", ");
    }
    return msg.str();
}

bool common_arg_utils::is_truthy(const std::string & value) {
    return value == "on" || value == "enabled" || value == "true" || value == "1";
}

bool common_arg_utils::is_falsey(const std::string & value) {
    return value == "off" || value == "disabled" || value == "false" || value == "0";
}

bool common_arg_utils::is_autoy(const std::string & value) {
    return value == "auto" || value == "-1";
}

// Simple CSV parser that handles quoted fields and escaped quotes
// example:
//    input:  value1,"value, with, commas","value with ""escaped"" quotes",value4
//    output: [value1] [value, with, commas] [value with "escaped" quotes] [value4]
static std::vector<std::string> parse_csv_row(const std::string& input) {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;

    for (size_t i = 0; i < input.length(); ++i) {
        char ch = input[i];

        if (ch == '"') {
            if (!in_quotes) {
                // start of quoted field (only valid if at beginning of field)
                if (!field.empty()) {
                    // quote appeared in middle of unquoted field, treat as literal
                    field += '"';
                } else {
                    in_quotes = true; // start
                }
            } else {
                if (i + 1 < input.length() && input[i + 1] == '"') {
                    // escaped quote: ""
                    field += '"';
                    ++i; // skip the next quote
                } else {
                    in_quotes = false; // end
                }
            }
        } else if (ch == ',') {
            if (in_quotes) {
                field += ',';
            } else {
                fields.push_back(std::move(field));
                field.clear();
            }
        } else {
            field += ch;
        }
    }

    // Add the last field
    fields.push_back(std::move(field));

    return fields;
}

// skip optimization here to reduce compile time, especially with ASan
#if defined(__clang__)
__attribute__((optnone))
#elif defined(__GNUC__)
__attribute__((optimize("O0")))
#endif
common_params_context common_params_parser_init(common_params & params, llama_example ex, void(*print_usage)(int, char **)) {
    // per-example default params
    // we define here to make sure it's included in llama-gen-docs
    if (ex == LLAMA_EXAMPLE_COMPLETION) {
        params.use_jinja = false;   // disable jinja by default
    } else if (ex == LLAMA_EXAMPLE_MTMD) {
        params.use_jinja = false;   // disable jinja by default
        params.sampling.temp = 0.2; // lower temp by default for better quality
    } else if (ex == LLAMA_EXAMPLE_SERVER) {
        params.n_parallel = -1;     // auto by default
    } else if (ex == LLAMA_EXAMPLE_TOKENIZE) {
        params.parse_special = true; // parse special tokens by default, like the old tokenize tool
    } else if (ex == LLAMA_EXAMPLE_TTS) {
        params.out_file = "output.wav";
        params.sampling.penalty_repeat = 1.05f;
        params.sampling.penalty_last_n = -1;
    }

    params.use_color = tty_can_use_colors();

    common_params_context ctx_arg(params);
    ctx_arg.print_usage = print_usage;
    ctx_arg.ex          = ex;

    std::string sampler_type_chars;
    std::string sampler_type_names;
    for (const auto & sampler : params.sampling.samplers) {
        sampler_type_chars += common_sampler_type_to_chr(sampler);
        sampler_type_names += common_sampler_type_to_str(sampler) + ";";
    }
    if (!sampler_type_names.empty()) {
        sampler_type_names.pop_back(); // remove last semicolon
    }

    /**
     * filter options by example
     * rules:
     * - all examples inherit options from LLAMA_EXAMPLE_COMMON
     * - if LLAMA_EXAMPLE_* is set (other than COMMON), we only show the option in the corresponding example
     * - if both {LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_*,} are set, we will prioritize the LLAMA_EXAMPLE_* matching current example
     */
    auto add_opt = [&](common_arg arg) {
        // download only exposes the handful of args explicitly tagged for it
        const bool inherit_common = ex != LLAMA_EXAMPLE_DOWNLOAD;
        if ((arg.in_example(ex) || (inherit_common && arg.in_example(LLAMA_EXAMPLE_COMMON))) && !arg.is_exclude(ex)) {
            ctx_arg.options.push_back(std::move(arg));
        }
    };

    add_opt(common_arg(
        {"-h", "--help", "--usage"},
        "print usage and exit",
        [](common_params & params) {
            params.usage = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--version"},
        "show version and build info",
        [](common_params &) {
            llama_print_build_info(llama_version());
            exit(0);
        }
    ));
    add_opt(common_arg(
        {"-cl", "--cache-list"},
        "show list of models in cache",
        [](common_params &) {
            auto models = common_list_cached_models();
            printf("number of models in cache: %zu\n", models.size());
            for (size_t i = 0; i < models.size(); i++) {
                printf("%4zu. %s\n", i + 1, models[i].to_string().c_str());
            }
            exit(0);
        }
    ));
    add_opt(common_arg(
        {"--completion-bash"},
        "print source-able bash completion script for llama.cpp",
        [](common_params & params) {
            params.completion = true;
        }
    ));
    add_opt(common_arg(
        {"--server-base"}, "URL",
        string_format("connect to this server instead of starting a new one, example: 'http://localhost:9931' (default: none)"),
        [](common_params & params, const std::string & value) {
            params.server_base = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--verbose-prompt"},
        string_format("print a verbose prompt before generation (default: %s)", params.verbose_prompt ? "true" : "false"),
        [](common_params & params) {
            params.verbose_prompt = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--display-prompt"},
        {"--no-display-prompt"},
        string_format("whether to print prompt at generation (default: %s)", params.display_prompt ? "true" : "false"),
        [](common_params & params, bool value) {
            params.display_prompt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-co", "--color"}, "[on|off|auto]",
        "Colorize output to distinguish prompt and user input from generations ('on', 'off', or 'auto', default: 'auto')\n"
        "'auto' enables colors when output is to a terminal",
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.use_color = true;
            } else if (is_falsey(value)) {
                params.use_color = false;
            } else if (is_autoy(value)) {
                params.use_color = tty_can_use_colors();
            } else {
                throw std::invalid_argument(
                    string_format("error: unknown value for --color: '%s'\n", value.c_str()));
            }
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP}));
    add_opt(common_arg(
        {"-t", "--threads"}, "N",
        string_format("number of CPU threads to use during generation (default: %d)", params.cpuparams.n_threads),
        [](common_params & params, int value) {
            params.cpuparams.n_threads = value;
            if (params.cpuparams.n_threads <= 0) {
                params.cpuparams.n_threads = std::thread::hardware_concurrency();
            }
            params.moe_cache_fit_keep.threads = true;
        }
    ).set_env("LLAMA_ARG_THREADS"));
    add_opt(common_arg(
        {"-tb", "--threads-batch"}, "N",
        "number of threads to use during batch and prompt processing (default: same as --threads)",
        [](common_params & params, int value) {
            params.cpuparams_batch.n_threads = value;
            if (params.cpuparams_batch.n_threads <= 0) {
                params.cpuparams_batch.n_threads = std::thread::hardware_concurrency();
            }
            params.moe_cache_fit_keep.threads_batch = true;
        }
    ));
    add_opt(common_arg(
        {"-C", "--cpu-mask"}, "M",
        "CPU affinity mask: arbitrarily long hex. Complements cpu-range (default: \"\")",
        [](common_params & params, const std::string & mask) {
            params.cpuparams.mask_valid = true;
            if (!parse_cpu_mask(mask, params.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ));
    add_opt(common_arg(
        {"-Cr", "--cpu-range"}, "lo-hi",
        "range of CPUs for affinity. Complements --cpu-mask",
        [](common_params & params, const std::string & range) {
            params.cpuparams.mask_valid = true;
            if (!parse_cpu_range(range, params.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid range");
            }
        }
    ));
    add_opt(common_arg(
        {"--cpu-strict"}, "<0|1>",
        string_format("use strict CPU placement (default: %u)\n", (unsigned) params.cpuparams.strict_cpu),
        [](common_params & params, const std::string & value) {
            params.cpuparams.strict_cpu = std::stoul(value);
        }
    ));
    add_opt(common_arg(
        {"--prio"}, "N",
        string_format("set process/thread priority : low(-1), normal(0), medium(1), high(2), realtime(3) (default: %d)\n", params.cpuparams.priority),
        [](common_params & params, int prio) {
            if (prio < GGML_SCHED_PRIO_LOW || prio > GGML_SCHED_PRIO_REALTIME) {
                throw std::invalid_argument("invalid value");
            }
            params.cpuparams.priority = (enum ggml_sched_priority) prio;
        }
    ));
    add_opt(common_arg(
        {"--poll"}, "<0...100>",
        string_format("use polling level to wait for work (0 - no polling, default: %u)\n", (unsigned) params.cpuparams.poll),
        [](common_params & params, const std::string & value) {
            params.cpuparams.poll = std::stoul(value);
        }
    ));
    add_opt(common_arg(
        {"-Cb", "--cpu-mask-batch"}, "M",
        "CPU affinity mask: arbitrarily long hex. Complements cpu-range-batch (default: same as --cpu-mask)",
        [](common_params & params, const std::string & mask) {
            params.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_mask(mask, params.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ));
    add_opt(common_arg(
        {"-Crb", "--cpu-range-batch"}, "lo-hi",
        "ranges of CPUs for affinity. Complements --cpu-mask-batch",
        [](common_params & params, const std::string & range) {
            params.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_range(range, params.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid range");
            }
        }
    ));
    add_opt(common_arg(
        {"--cpu-strict-batch"}, "<0|1>",
        "use strict CPU placement (default: same as --cpu-strict)",
        [](common_params & params, int value) {
            params.cpuparams_batch.strict_cpu = value;
        }
    ));
    add_opt(common_arg(
        {"--prio-batch"}, "N",
        string_format("set process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d)\n", params.cpuparams_batch.priority),
        [](common_params & params, int prio) {
            if (prio < 0 || prio > 3) {
                throw std::invalid_argument("invalid value");
            }
            params.cpuparams_batch.priority = (enum ggml_sched_priority) prio;
        }
    ));
    add_opt(common_arg(
        {"--poll-batch"}, "<0|1>",
        "use polling to wait for work (default: same as --poll)",
        [](common_params & params, int value) {
            params.cpuparams_batch.poll = value;
        }
    ));
    add_opt(common_arg(
        {"-lcs", "--lookup-cache-static"}, "FNAME",
        "path to static lookup cache to use for lookup decoding (not updated by generation)",
        [](common_params & params, const std::string & value) {
            params.speculative.ngram_cache.lookup_cache_static = value;
        }
    ).set_examples({LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-lcd", "--lookup-cache-dynamic"}, "FNAME",
        "path to dynamic lookup cache to use for lookup decoding (updated by generation)",
        [](common_params & params, const std::string & value) {
            params.speculative.ngram_cache.lookup_cache_dynamic = value;
        }
    ).set_examples({LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-c", "--ctx-size"}, "N",
        string_format("size of the prompt context (default: %d, 0 = loaded from model)", params.n_ctx),
        [](common_params & params, int value) {
            params.n_ctx = value;
            if (value == 0) {
                // disable context reduction in llama_params_fit if the user explicitly requests the full context size:
                params.fit_params_min_ctx = UINT32_MAX;
            }
        }
    ).set_env("LLAMA_ARG_CTX_SIZE"));
    add_opt(common_arg(
        { "--kv-unified-per-slot" }, "N",
        "context limit per parallel slot (default: unset, behavior unchanged).\n"
        "when set without -c/--ctx-size, the shared KV pool is sized to n_parallel*N",
        [](common_params & params, int value) {
            params.kv_unified_per_slot = value;
        }
    ).set_env("LLAMA_ARG_KV_UNIFIED_PER_SLOT").set_examples({ LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_FIT_PARAMS }));
    add_opt(common_arg(
        {"-n", "--predict", "--n-predict"}, "N",
        string_format(
            ex == LLAMA_EXAMPLE_COMPLETION
                ? "number of tokens to predict (default: %d, -1 = infinity, -2 = until context filled)"
                : "number of tokens to predict (default: %d, -1 = infinity)",
            params.n_predict),
        [](common_params & params, int value) {
            params.n_predict = value;
        }
    ).set_env("LLAMA_ARG_N_PREDICT"));
    add_opt(common_arg(
        {"-b", "--batch-size"}, "N",
        string_format("logical maximum batch size (default: %d)", params.n_batch),
        [](common_params & params, int value) {
            params.n_batch = value;
            params.moe_cache_fit_keep.n_batch = true;
        }
    ).set_env("LLAMA_ARG_BATCH"));
    add_opt(common_arg(
        {"-ub", "--ubatch-size"}, "N",
        string_format("physical maximum batch size (default: %d)", params.n_ubatch),
        [](common_params & params, int value) {
            params.n_ubatch = value;
            params.moe_cache_fit_keep.n_ubatch = true;
        }
    ).set_env("LLAMA_ARG_UBATCH"));
    add_opt(common_arg(
        {"--keep"}, "N",
        string_format("number of tokens to keep from the initial prompt (default: %d, -1 = all)", params.n_keep),
        [](common_params & params, int value) {
            params.n_keep = value;
        }
    ));
    add_opt(common_arg(
        {"--swa-full"},
        string_format("use full-size SWA cache (default: %s)\n"
            "[(more info)](https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)", params.swa_full ? "true" : "false"),
        [](common_params & params) {
            params.swa_full = true;
        }
    ).set_env("LLAMA_ARG_SWA_FULL"));
    add_opt(common_arg(
        {"-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"}, "N",
        string_format("max number of context checkpoints to create per slot (default: %d)"
            "[(more info)](https://github.com/ggml-org/llama.cpp/pull/15293)", params.n_ctx_checkpoints),
        [](common_params & params, int value) {
            params.n_ctx_checkpoints = value;
        }
    ).set_env("LLAMA_ARG_CTX_CHECKPOINTS").set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-cms", "--checkpoint-min-step"}, "N",
        string_format("minimum spacing between context checkpoints in tokens (default: %d, 0 = no minimum)", params.checkpoint_min_step),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("checkpoint-min-step must be non-negative");
            }
            params.checkpoint_min_step = value;
        }
    ).set_env("LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--checkpoint-max-gap"}, "N",
        string_format("floor on the exponential thinning of context checkpoints: two kept checkpoints are never further apart than N tokens, "
                      "so a divergence deep in the conversation re-prefills at most N (default: %d, 0 = thinning alone)", params.checkpoint_max_gap),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("checkpoint-max-gap must be non-negative");
            }
            params.checkpoint_max_gap = value;
        }
    ).set_env("LLAMA_ARG_CHECKPOINT_MAX_GAP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--checkpoint-grid"}, "N",
        string_format("take a context checkpoint at every multiple of N tokens, so a conversation restored from disk has a resume point "
                      "within N of where a request diverges (default: %d, 0 = relative placement only)", params.checkpoint_grid),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("checkpoint-grid must be non-negative");
            }
            params.checkpoint_grid = value;
        }
    ).set_env("LLAMA_ARG_CHECKPOINT_GRID").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--checkpoint-no-sliver"},
        "the schedule fallback counts from the checkpoint taken at the start of a batch, so a grid point does not cut "
        "a 1-token batch after it (default: off)",
        [](common_params & params) {
            params.checkpoint_no_sliver = true;
        }
    ).set_env("LLAMA_ARG_CHECKPOINT_NO_SLIVER").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--checkpoint-tip-ubatch"},
        "cap the near-end checkpoint offsets by n_ubatch instead of n_batch, so -b above -ub keeps the ubatch "
        "partition and the tip checkpoints of -b = -ub (default: off)",
        [](common_params & params) {
            params.checkpoint_tip_ubatch = true;
        }
    ).set_env("LLAMA_ARG_CHECKPOINT_TIP_UBATCH").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-cram", "--cache-ram"}, "N",
        string_format("set the maximum cache size in MiB (default: %d, 0 for decision models, -1 - no limit, 0 - disable)"
            "[(more info)](https://github.com/ggml-org/llama.cpp/pull/16391)", params.cache_ram_mib),
        [](common_params & params, int value) {
            params.cache_ram_mib = value;
            params.cache_ram_explicit = true;
        }
    ).set_env("LLAMA_ARG_CACHE_RAM").set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--drop-cut-calls"},
        string_format("[cut-call] a reply returned whole drops a tool call whose arguments are not valid JSON, such as one "
            "cut by max_tokens, instead of returning the truncated arguments (default: %s). Streamed replies are "
            "unchanged", params.drop_cut_calls ? "enabled" : "disabled"),
        [](common_params & params) {
            params.drop_cut_calls = true;
        }
    ).set_env("LLAMA_ARG_DROP_CUT_CALLS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prefill-short"}, "N",
        string_format("[prefill-short] a prompt with at most N tokens left to prefill is not held back by "
            "--decode-per-prefill or --decode-share-ms (default: %d, 0 = off). Such a prompt costs the generating "
            "slots one small batch, and holding it back adds the whole decode share to its first token",
            params.prefill_short),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--prefill-short must be >= 0");
            }
            params.prefill_short = value;
        }
    ).set_env("LLAMA_ARG_PREFILL_SHORT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--seq-pack"},
        string_format("[seq-pack] a new conversation takes the sequence id that keeps the running ids one consecutive "
            "range (default: %s). Without a unified KV a DSV4 ubatch holds only consecutive ids, so generations "
            "on ids 0 and 2 decode as two ubatches", params.seq_pack ? "enabled" : "disabled"),
        [](common_params & params) {
            params.seq_pack = true;
        }
    ).set_env("LLAMA_ARG_SEQ_PACK").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--seq-relocate"},
        string_format("[seq-relocate] a returning conversation resident on a sequence id that splits the running ids "
            "goes through the prompt cache to a free id that keeps them consecutive (default: %s). The state is "
            "copied out and back once, instead of every round of its generation running as a second ubatch",
            params.seq_relocate ? "enabled" : "disabled"),
        [](common_params & params) {
            params.seq_relocate = true;
        }
    ).set_env("LLAMA_ARG_SEQ_RELOCATE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--seq-pack-all"},
        string_format("[seq-pack-all] a task seated on a sequence id that splits the running ids, by any path (an LRU "
            "seat, a re-seat, a weak prompt match), moves to a free id beside them before it starts; a sequence with "
            "state goes through the prompt cache (default: %s)", params.seq_pack_all ? "enabled" : "disabled"),
        [](common_params & params) {
            params.seq_pack_all = true;
        }
    ).set_env("LLAMA_ARG_SEQ_PACK_ALL").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--defer-wake-all"},
        string_format("a finished disk-tier read re-offers every deferred task instead of one (default: %s). Two requests "
            "waiting for the same record share one read, so one wake left the second deferred until a seat was "
            "released - a whole generation later, with a seat free", params.defer_wake_all ? "enabled" : "disabled"),
        [](common_params & params) {
            params.defer_wake_all = true;
        }
    ).set_env("LLAMA_ARG_DEFER_WAKE_ALL").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--slot-quantum"}, "N",
        string_format("[preempt] number of generated tokens after which a slot yields its seat to waiting work. The "
            "cells stay where they are, so it resumes producing an identical continuation from its own KV "
            "(default: %d, 0 = disabled). Only fires while other requests are queued, so an idle "
            "server pays nothing", params.slot_quantum),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--slot-quantum must be >= 0");
            }
            params.slot_quantum = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_QUANTUM"));
    add_opt(common_arg(
        {"--slot-resume-after"}, "N",
        string_format("[preempt] resume a suspended generation even when new work is queued, once it has "
            "waited this many ms (default: %d). Prevents a long generation from being starved by a "
            "stream of short ones", params.slot_resume_after_ms),
        [](common_params & params, int value) {
            params.slot_resume_after_ms = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_RESUME_AFTER"));
    add_opt(common_arg(
        {"--slot-defer-aging"}, "N",
        string_format("[admission] how long a deferred request may lose the seat to a cheaper one before it outranks "
            "every state (default: %d ms). A deferred request is ordered by what its conversation costs to serve - "
            "resident in the KV, a state in RAM, a record on NVMe, or a full prefill - so the cheap one goes first; "
            "past this age the order is arrival again and nobody starves", params.slot_defer_aging_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--slot-defer-aging must be >= 0");
            }
            params.slot_defer_aging_ms = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_DEFER_AGING"));
    add_opt(common_arg(
        {"--slot-defer-rank"},
        {"--no-slot-defer-rank"},
        string_format("[admission] order deferred requests by the depth their conversation would resume from - the cells it still "
            "holds, a state in RAM, a record on NVMe, or nothing - so the cheapest to serve takes the seat that frees up. "
            "A request that carried an x_hint is always ranked; this makes every request ranked (default: %s = arrival order)",
            params.slot_defer_rank ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.slot_defer_rank = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--slot-deadline-preempt"},
        {"--no-slot-deadline-preempt"},
        string_format("[deadline] make --slot-resume-after a hard bound: a suspended generation that has waited that long takes "
            "a seat (and, if it needs them, an id and KV room) from the running generation that has had its seat the "
            "longest, with a copy of that one's state (default: %s). Off, it only wins a seat that frees up on its own",
            params.slot_deadline_preempt ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.slot_deadline_preempt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_DEADLINE_PREEMPT"));
    add_opt(common_arg(
        {"--pool-resume-draft-drop"},
        {"--no-pool-resume-draft-drop"},
        string_format("[resume] a suspended generation's two state halves are priced together before either is copied: its draft cells "
            "are counted by the draft's own memory, and past --slot-resume-after the conversation comes back with the draft it "
            "cannot pay for dropped (drafting stays off for that sequence until it is prefilled again) instead of waiting on cells "
            "nobody may take from anyone (default: %s). Off: the all-or-nothing restore, where a draft half that does not fit loses "
            "the whole state and every retry pays the target's copy again (darwin-0, task 24024: 32 attempts, 58 s)",
            params.pool_resume_draft_drop ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.pool_resume_draft_drop = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_POOL_RESUME_DRAFT_DROP"));
    add_opt(common_arg(
        {"--decode-per-prefill"}, "N",
        string_format("[ratio] while a prompt is being prefilled and other slots are generating, run N decode-only batches "
            "between two prefill batches (default: %d, 0 = merge prefill and decode into every batch). Merged, a "
            "generating slot gets ONE token per prefill batch, so its rate becomes the prefill's batch rate "
            "(measured on GLM: 0.34 t/s against 43 during a 174k-token prefill); N gives decode its own clock at the "
            "price of N small batches per prefill batch", params.decode_per_prefill),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--decode-per-prefill must be >= 0");
            }
            params.decode_per_prefill = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_DECODE_PER_PREFILL"));
    add_opt(common_arg(
        {"--prefill-chunk"}, "N",
        string_format("[chunk] the most prompt tokens one conversation may put in a batch while another slot is generating "
            "(default: %d, 0 = the whole n_batch). A prefill batch is the unit of exclusion for everyone else: the "
            "generating slots are batched with it but sampled only when it returns, so its length is their worst "
            "inter-token gap. A prefill with nothing generating beside it is never held to this - it keeps its whole "
            "n_batch. Costs a few percent of prefill throughput in per-batch overhead", params.prefill_chunk),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--prefill-chunk must be >= 0");
            }
            params.prefill_chunk = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PREFILL_CHUNK"));
    add_opt(common_arg(
        {"--prefill-fair"},
        {"--no-prefill-fair"},
        string_format("[chunk] a capped prefill pass goes to the prompt that has gone longest without a chunk, instead of "
            "to the first slot in slot order (default: %s). Under a cap one pass carries one chunk and the first waiting "
            "prompt spends it, so a deep prefill leaves the prompts behind it only the slack it does not take: a "
            "2696-token prompt beside an 88k one got 6 of 46 passes and 149 tokens/s against 1400 alone (darwin-1). "
            "Rotating the pass bounds a newcomer's first token without lengthening the batch the generating slots wait on",
            params.prefill_fair ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.prefill_fair = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PREFILL_FAIR"));
    add_opt(common_arg(
        {"--prefill-order"}, "POLICY",
        string_format(
            "[srf] which waiting prompt spends a capped prefill pass. Both orders need --prefill-chunk: with no cap the\n"
            "whole batch goes to one prompt and there is no pass to share. 'rotate' (default) is today's rule - with\n"
            "--prefill-fair the prompt that has gone longest without a chunk, without it the first slot in slot order.\n"
            "'srf' gives the pass to the prompt with the fewest tokens left, so a short prompt arriving behind a deep one\n"
            "is answered in its own passes and the deep one waits (sushi's pickPrefill, sched_policy.zig:794).\n"
            "--prefill-max-wait-passes (or --prefill-max-wait-ms) bounds what that can starve. (default: %s)",
            params.prefill_order_policy == 0 ? "rotate" : "srf"
        ),
        [](common_params & params, const std::string & value) {
            if (value == "rotate") {
                params.prefill_order_policy = 0;
            } else if (value == "srf") {
                params.prefill_order_policy = 1;
            } else {
                throw std::invalid_argument("error: --prefill-order must be 'rotate' or 'srf'\n");
            }
        }
    ).set_env("LLAMA_ARG_PREFILL_ORDER").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prefill-max-wait-ms"}, "N",
        string_format(
            "[srf] how long a prompt may go without a chunk before it goes next whatever its length (default: %d ms,\n"
            "0 = no bound). Shortest-first starves the deep prompt by design - every arrival is shorter than what is left\n"
            "of it - so a prompt's priority rises with the time it has waited and reaches the front at this bound: no\n"
            "prompt waits longer than this for a pass. This bound is in wall time; --prefill-max-wait-passes bounds\n"
            "the same starvation in capped passes and rules over this one when both are set", params.prefill_max_wait_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--prefill-max-wait-ms must be >= 0");
            }
            params.prefill_max_wait_ms = value;
        }
    ).set_env("LLAMA_ARG_PREFILL_MAX_WAIT_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prefill-max-wait-passes"}, "N",
        string_format(
            "[srf] how many capped prefill passes a prompt may be passed over before it goes next whatever its length\n"
            "(default: %s, 0 = no bound). The bound is counted in passes, and it rules over --prefill-max-wait-ms\n"
            "when both are set; without this flag the ms bound rules as before",
            params.prefill_max_wait_passes >= 0
                ? string_format("%d passes", params.prefill_max_wait_passes).c_str()
                : "unset, --prefill-max-wait-ms rules"),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--prefill-max-wait-passes must be >= 0");
            }
            params.prefill_max_wait_passes = value;
        }
    ).set_env("LLAMA_ARG_PREFILL_MAX_WAIT_PASSES").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prefill-priority"},
        {"--no-prefill-priority"},
        string_format(
            "[priority] a capped prefill pass goes to the lowest (class, key): a request whose X-Llama-Priority\n"
            "header (or \"priority\" body field) says batch is passed over for one that does not, today's key\n"
            "inside a class. Absent is interactive, so only work demoted on purpose loses anything. A batch\n"
            "prompt passed over --prefill-priority-max-passes capped passes ranks at the head of the interactive\n"
            "class until it is served, so batch keeps at least 1 pass in 17 (default: %s)",
            params.prefill_priority ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.prefill_priority = value;
        }
    ).set_env("LLAMA_ARG_PREFILL_PRIORITY").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prefill-priority-max-passes"}, "N",
        string_format(
            "[priority] how many capped prefill passes a batch prompt may be passed over before it ranks at the\n"
            "head of the interactive class for one pass, then ages again (default: %d, 0 = no aging). Only read\n"
            "with --prefill-priority", params.prefill_priority_max_passes),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--prefill-priority-max-passes must be >= 0");
            }
            params.prefill_priority_max_passes = value;
        }
    ).set_env("LLAMA_ARG_PREFILL_PRIORITY_MAX_PASSES").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--decode-per-prefill-interactive"}, "N",
        string_format(
            "[priority] decode-only batches between two prefill batches while a batch prompt holds the pass and\n"
            "an interactive slot is generating (default: %s = 2 * --decode-per-prefill). The interactive reader is\n"
            "paid more while the demoted prompt prefills; --decode-per-prefill rules when the flag is off",
            params.decode_per_prefill_interactive >= 0
                ? string_format("%d", params.decode_per_prefill_interactive).c_str()
                : "unset, 2 * --decode-per-prefill"),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--decode-per-prefill-interactive must be >= 0");
            }
            params.decode_per_prefill_interactive = value;
        }
    ).set_env("LLAMA_ARG_DECODE_PER_PREFILL_INTERACTIVE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--decode-per-prefill-batch"}, "N",
        string_format(
            "[priority] decode-only batches between two prefill batches while an interactive prompt holds the\n"
            "pass and only batch slots generate (default: %s = max(1, --decode-per-prefill / 4)). Batch\n"
            "generations are paid less while interactive work prefills; both bounds are finite, so neither class\n"
            "starves",
            params.decode_per_prefill_batch >= 0
                ? string_format("%d", params.decode_per_prefill_batch).c_str()
                : "unset, max(1, --decode-per-prefill / 4)"),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--decode-per-prefill-batch must be >= 0");
            }
            params.decode_per_prefill_batch = value;
        }
    ).set_env("LLAMA_ARG_DECODE_PER_PREFILL_BATCH").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prefill-yield-layers"}, "N",
        string_format(
            "[layer-yield] while slots are generating, a prefill ubatch stops after every N layers and the generating\n"
            "slots take a decode step inside the pause, instead of riding along in the prefill batch (default: %d, 0 = off).\n"
            "Draft contexts stop sharing the target's compute buffers when this is on",
            params.prefill_yield_layers),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--prefill-yield-layers must be >= 0");
            }
            params.prefill_yield_layers = value;
        }
    ).set_env("LLAMA_ARG_PREFILL_YIELD_LAYERS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prefill-yield-min"}, "N",
        string_format("[layer-yield] smallest prefill ubatch, in tokens, that pauses (default: %d)", params.prefill_yield_min),
        [](common_params & params, int value) {
            if (value < 1) {
                throw std::invalid_argument("--prefill-yield-min must be >= 1");
            }
            params.prefill_yield_min = value;
        }
    ).set_env("LLAMA_ARG_PREFILL_YIELD_MIN").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--decode-share-ms"}, "N",
        string_format(
            "[ratio] ms of forward time the generating slots get between two prefill passes while both kinds of work\n"
            "exist (default: %d, 0 = off, and --decode-per-prefill's batch count decides). A count of batches is the\n"
            "wrong unit once drafting changes the step time: 8 batches are 8 tokens at a 20 ms step and 8 tokens at a\n"
            "120 ms one. Wall time keeps the share the same at any step time (sushi's decode share, sched_policy.zig:530)",
            params.decode_share_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--decode-share-ms must be >= 0");
            }
            params.decode_share_ms = value;
        }
    ).set_env("LLAMA_ARG_DECODE_SHARE_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--rt-sched"},
        {"--no-rt-sched"},
        string_format(
            "[rt-sched] soft-realtime decode (default: %s). Sequences much deeper than the shallowest interactive one, "
            "and background prompts being read, sit out steps while an interactive sequence is behind its rate "
            "(--rt-itl-ms); they step with everything else when it has slack, and never get less than --rt-bg-share "
            "of wall time. A request is background when X-Llama-Priority or the \"priority\" field says batch or "
            "background; anything else is interactive. Replaces --decode-share-ms while a split is in force",
            params.rt_sched ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.rt_sched = value;
        }
    ).set_env("LLAMA_ARG_RT_SCHED").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--rt-itl-ms"}, "MS",
        string_format("[rt-sched] the interactive rate target, ms per token per sequence (default: %.1f)", (double) params.rt_itl_ms),
        [](common_params & params, const std::string & value) {
            params.rt_itl_ms = std::stof(value);
            if (params.rt_itl_ms <= 0.0f) {
                throw std::invalid_argument("--rt-itl-ms must be > 0");
            }
        }
    ).set_env("LLAMA_ARG_RT_ITL_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--rt-bg-share"}, "F",
        string_format("[rt-sched] the least wall-time share the slow set gets while split, 0..1 (default: %.2f); a deep "
            "interactive sequence in the slow set raises it to 0.5", (double) params.rt_bg_share),
        [](common_params & params, const std::string & value) {
            params.rt_bg_share = std::stof(value);
            if (params.rt_bg_share < 0.0f || params.rt_bg_share > 1.0f) {
                throw std::invalid_argument("--rt-bg-share must be in 0..1");
            }
        }
    ).set_env("LLAMA_ARG_RT_BG_SHARE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--rt-split-ratio"}, "R",
        string_format("[rt-sched] split only when a step with the slow set measures R fast steps or more (default: %.1f)",
            (double) params.rt_split_ratio),
        [](common_params & params, const std::string & value) {
            params.rt_split_ratio = std::stof(value);
        }
    ).set_env("LLAMA_ARG_RT_SPLIT_RATIO").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--rt-burst"}, "N",
        string_format("[rt-sched] tokens an interactive sequence may bank ahead of, or fall behind, its rate (default: %d)",
            params.rt_burst),
        [](common_params & params, int value) {
            params.rt_burst = std::max(1, value);
        }
    ).set_env("LLAMA_ARG_RT_BURST").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--rt-deep-min"}, "N",
        string_format("[rt-sched] a generation is deep past max(N, 4 x the shallowest interactive one) tokens (default: %d)",
            params.rt_deep_min),
        [](common_params & params, int value) {
            params.rt_deep_min = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_RT_DEEP_MIN").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--rt-bg-chunk"}, "N",
        string_format("[rt-sched] cap on a background prompt's chunk while split, so one pass is a short stall for the "
            "interactive sequences (default: %d, 0 = --prefill-chunk)", params.rt_bg_chunk),
        [](common_params & params, int value) {
            params.rt_bg_chunk = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_RT_BG_CHUNK").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-dir"}, "DIR[@MIB|@ro]",
        "[cache-pool] a directory this replica writes its disk cache into, one per device; repeatable. Row groups "
        "and records are spread over them, a group lives in exactly one, and --cache-tier-disk-mib stays one budget across "
        "all of them. --slot-save-path is always one of them. [dir-caps] DIR@MIB gives the device a budget of its own: "
        "new records and packs go to the device with the most room under its cap, and the total is the sum of the caps "
        "(--cache-tier-disk-mib is then ignored). DIR@ro (or DIR@0) is read-only: its records stay readable and are "
        "evicted with the rest, nothing new is written there. Once one directory has a cap, every pool directory needs one",
        [](common_params & params, const std::string & value) {
            std::string dir = value;
            int64_t     cap = -1;
            const size_t at = value.rfind('@');
            if (at != std::string::npos && value.find('/', at) == std::string::npos) {
                const std::string suf = value.substr(at + 1);
                if (suf == "ro") {
                    cap = 0;
                } else if (!suf.empty() && suf.size() <= 12 &&
                           std::all_of(suf.begin(), suf.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                    cap = std::stoll(suf);
                } else {
                    throw std::invalid_argument("--cache-tier-dir " + value + ": the suffix after '@' is a cap in MiB or 'ro'");
                }
                dir = value.substr(0, at);
                if (dir.empty()) {
                    throw std::invalid_argument("--cache-tier-dir " + value + ": no directory before '@'");
                }
            }
            params.cache_dirs.push_back(dir);
            params.cache_dir_caps.push_back(cap);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-disk-mib"}, "N",
        string_format("[l2-spill] max size in MiB of the level-2 (disk) prompt cache, 0 = no limit "
            "(default: %d). Requires --slot-save-path; evicted prompt-cache entries are spilled there "
            "instead of being destroyed", params.cache_disk_mib),
        [](common_params & params, int value) {
            params.cache_disk_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_DISK_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-spill-seconds"}, "N",
        string_format("[l2-spill] spill resident prompt-cache entries to disk every N seconds so a hard "
            "kill or OOM only loses the last N seconds, not the whole RAM tier. 0 = spill only on "
            "full/exit/sleep (default: %d). Requires --slot-save-path", params.cache_spill_seconds),
        [](common_params & params, int value) {
            params.cache_spill_seconds = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_SPILL_SECONDS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-active-seconds"}, "N",
        string_format("[deep-reuse] an entry hit within N seconds is 'active' and stays resident in RAM "
            "while older entries spill to disk first. 0 = LRU decides, no active/dead split (default: %d). "
            "Requires --slot-save-path", params.cache_active_seconds),
        [](common_params & params, int value) {
            params.cache_active_seconds = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_ACTIVE_SECONDS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-reap-seconds"}, "N",
        string_format("[deep-reuse] a spilled entry idle longer than N seconds is reaped from disk regardless "
            "of the size budget. 0 = size-only trimming (default: %d). Requires --slot-save-path", params.cache_reap_seconds),
        [](common_params & params, int value) {
            params.cache_reap_seconds = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_REAP_SECONDS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-stale-key-seconds"}, "N",
        string_format("[l2-spill] files of this model under another key (an older geometry or build) whose newest "
            "file is older than N seconds are removed from the cache directories; files no record or store of this "
            "key accounts for are charged to --cache-tier-disk-mib. 0 = never remove (default: %d)", params.cache_stale_key_seconds),
        [](common_params & params, int value) {
            params.cache_stale_key_seconds = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_STALE_KEY_SECONDS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-trim-recent-min"}, "N",
        string_format("[trim] --cache-tier-disk-mib evicts by last use (a restore, a peer's read through the serve, a "
            "forward) and never takes a record used in the last N minutes; 0 = no such window (default: %d)",
            params.cache_trim_recent_min),
        [](common_params & params, int value) {
            params.cache_trim_recent_min = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_TRIM_RECENT_MIN").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-trim-mib-per-min"}, "N",
        string_format("[trim] a directory over --cache-tier-disk-mib is trimmed by at most N MiB a minute, so a "
            "restart over its budget does not drop it in one sweep; 0 = no bound (default: %d)",
            params.cache_trim_mib_per_min),
        [](common_params & params, int value) {
            params.cache_trim_mib_per_min = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_TRIM_MIB_PER_MIN").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-trim-free-gib"}, "N",
        string_format("[trim] with less than N GiB free on a cache directory's filesystem the trim rate bound and "
            "the recent window are off (a read in flight is still kept); 0 = never (default: %d)",
            params.cache_trim_free_gib),
        [](common_params & params, int value) {
            params.cache_trim_free_gib = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_TRIM_FREE_GIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-wt-tokens"}, "N",
        string_format("[cache-wt] write a prefill chunk through to the disk cache once N new tokens exist "
            "past the last written point, so the KV reaches disk during the request instead of at eviction. "
            "-1 = auto: the boundary is set from what one snapshot costs this model - the rows it "
            "writes against the state a span does not carry - so the repeated part of a write stays the smaller "
            "half. Measured on the qwen4exp dummy: 1.0x the state at the auto boundary, 3.9x at one snapshot per "
            "row group. A boundary shorter than a row group takes effect at the group - a snapshot names whole "
            "groups only - and auto aligns its boundary the same way. Auto needs row groups (see "
            "--cache-tier-group-tokens) and writes nothing without them, because "
            "a whole-state snapshot is (N/wt + 1)/2 times the final state - ~12.7x at wt=4096 over 100k tokens. "
            "0 = off, which is the default (default: %d): a conversation is written when it leaves its seat, not "
            "every turn. Requires --slot-save-path", params.cache_wt_tokens),
        [](common_params & params, int value) {
            if (value < -1) {
                throw std::invalid_argument("cache-wt-tokens must be -1 (auto), 0 (off) or a positive distance");
            }
            params.cache_wt_tokens = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_WT_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-record-shape"}, "{grouped,whole}",
        "[cache-pack] the shape of the snapshot written when a conversation stops, is evicted or the server shuts "
        "down. `grouped` writes its rows into the packs and names them - the form write-through produces, which a "
        "restore reads through the row-group path - and `whole` writes one file holding the whole state. A "
        "conversation whose rows can no longer be read back from a seat is written whole whatever this says, so a "
        "tier holds both forms (default: grouped). Requires --slot-save-path",
        [](common_params & params, const std::string & value) {
            if (value == "grouped") {
                params.cache_record_grouped = true;
            } else if (value == "whole") {
                params.cache_record_grouped = false;
            } else {
                throw std::invalid_argument("cache-record-shape must be 'grouped' or 'whole'");
            }
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RECORD_SHAPE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-write-at-reply-end"}, "{on,off}",
        "[cache-pack] write a conversation down when its reply ends, with write-through off. `on` puts the rows on "
        "disk before the seat can be taken away, so an eviction or a shutdown has nothing left to write; `off` "
        "writes only at eviction and at shutdown, which is one write per conversation instead of one per turn "
        "(default: on). With write-through on, every boundary already writes and this changes nothing",
        [](common_params & params, const std::string & value) {
            if (value == "on") {
                params.cache_write_at_reply_end = true;
            } else if (value == "off") {
                params.cache_write_at_reply_end = false;
            } else {
                throw std::invalid_argument("cache-write-at-reply-end must be 'on' or 'off'");
            }
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_WRITE_AT_REPLY_END").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-state-dtype"}, "{f32,bf16,f8}",
        "[state-dtype] the dtype a stored state's recurrent half is kept in. `f32` is what the model computes; "
        "`bf16` halves the checkpoint and partial state streams of a hybrid model, which are most of what the disk "
        "tier writes, and `f8` quarters them (e4m3 with one absmax scale per row, at about 6% error per value). The "
        "attention rows are untouched - they are already the smaller half - and every state blob carries its own "
        "type tag, so a record written any of these restores with any setting (default: f32)",
        [](common_params & params, const std::string & value) {
            if (value == "f32") {
                params.cache_state_dtype = COMMON_CACHE_STATE_DTYPE_F32;
            } else if (value == "bf16") {
                params.cache_state_dtype = COMMON_CACHE_STATE_DTYPE_BF16;
            } else if (value == "f8") {
                params.cache_state_dtype = COMMON_CACHE_STATE_DTYPE_F8;
            } else {
                throw std::invalid_argument("cache-state-dtype must be 'f32', 'bf16' or 'f8'");
            }
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_STATE_DTYPE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-wt-stage-mib"}, "N",
        string_format("[stage-cap] the most row bytes one write-through pass walks. A deep conversation's snapshot is "
            "gigabytes and every byte of it is a copy on the server thread with the batch waiting, so a pass that "
            "would exceed this walks fewer windows and the rest is the next pass's backlog; the record it writes is "
            "priced as before. 0 = one pass walks the whole snapshot (default: %d)", params.cache_wt_stage_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("error: invalid value for --cache-tier-wt-stage-mib\n");
            }
            params.cache_wt_stage_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_WT_STAGE_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-group-tokens"}, "N",
        string_format("[cache-pack] write write-through snapshots as content-addressed row groups of N tokens "
            "each, in append-only packs, instead of one whole-state file per snapshot: a snapshot writes only "
            "the groups past the seat's written point, so conversations that share a prefix share their bytes "
            "on disk and the write amplification of the whole-state snapshot (phase 1 measured 4.1x) goes away. "
            "0 = off, which puts every snapshot back into one whole-state file (default: %d). A row group is the "
            "smallest unit a write-through snapshot can name, so it is also the shortest boundary "
            "--cache-tier-wt-tokens can ask for. Requires --slot-save-path",
            params.cache_group_tokens),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-group-tokens must be non-negative");
            }
            params.cache_group_tokens = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_GROUP_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-disk-peer"}, "DIR",
        "[cache-pack] a cache directory another replica of this model writes: on a local miss its records are "
        "searched too, and a conversation found there is restored from its rows and checkpoint states. Never "
        "written, punched or evicted by this process. Repeatable. Requires --slot-save-path",
        [](common_params & params, const std::string & value) {
            params.cache_disk_peer.push_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-refresh-ms"}, "N",
        string_format("[cache-pack] a peer writes its cache while this replica runs, so a prefix-lookup miss "
            "re-lists the peer directories for records written since the last listing, and re-reads their pack "
            "files for groups appended since. Listed at most once every N ms: a burst of misses would otherwise "
            "stat every peer file once per request. 0 = list the peers once, at startup (default: %d)",
            params.cache_peer_refresh_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-peer-refresh-ms must be non-negative");
            }
            params.cache_peer_refresh_ms = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_PEER_REFRESH_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-index-mib"}, "N",
        string_format("[cache-pack] the most bytes this replica's views of its peers' records may hold. A view is an "
            "index of a peer's record - a hash per block of tokens, the row groups it names, its paths - and the RAM "
            "budget does not see it, so it has a cap of its own: the least recently used views are evicted past it, "
            "and a view evicted is not indexed again until the peer rewrites its record. 0 = no cap (default: %d)",
            params.cache_peer_index_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-peer-index-mib must be non-negative");
            }
            params.cache_peer_index_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_PEER_INDEX_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-own-index-mib"}, "N",
        string_format("[cache-pack] the most bytes this replica's views of its own disk-only records may hold. A view is "
            "an index of a record this box wrote - a hash per block of tokens, the row groups it names, its paths - and "
            "the RAM budget does not see it, so it has a cap of its own: the least recently used views are evicted past "
            "it, each with its record, as the disk budget's eviction takes one. 0 = no cap (default: %d)",
            params.cache_own_index_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-own-index-mib must be non-negative");
            }
            params.cache_own_index_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_OWN_INDEX_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-record-tokens"}, "N",
        string_format("[cache-pack] write a snapshot's record only once the rows past the newest one reach N "
            "tokens; between those points a pass stages its rows and names nothing, so the state a span cannot "
            "carry is rewritten a fraction as often. What a crash keeps is the newest record, up to N tokens "
            "below the conversation's tip. 0 = a record with every pass (default: %d). Requires "
            "--cache-tier-group-tokens", params.cache_record_tokens),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-record-tokens must be non-negative");
            }
            params.cache_record_tokens = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RECORD_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-wt-delay"}, "N",
        string_format("[cache-wt] seconds a write-through record waits before its write starts. A newer record of "
            "the same conversation replaces the waiting one and restarts the clock, so a conversation that turns "
            "every few seconds writes nothing until it stops growing; an eviction or a shutdown flushes at once. "
            "Measured on a day of production (phase 1): 83.9%% of record bytes were never read back and the median "
            "life of an unread record was 6.9 s, so a delay of 60 s skips most of them at the cost of a crash "
            "window of the same length. 0 = write immediately (default: %d). Requires --slot-save-path",
            params.cache_wt_delay_s),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-wt-delay must be non-negative");
            }
            params.cache_wt_delay_s = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_WT_DELAY").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-idle-write-seconds"}, "N",
        string_format("[wear] write a conversation to the disk tier once it has been idle for N seconds - no seat, "
            "no request - and is not on the disk yet. This is the safety net behind write-on-evict: Writes are "
            "made when a conversation leaves its seat, and a conversation that is never pushed out is kept in RAM "
            "until this writes it down. 0 = off (default: %d). Requires --cache-tier-disk-mib",
            params.cache_idle_write_seconds),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-idle-write-seconds must be non-negative");
            }
            params.cache_idle_write_seconds = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_IDLE_WRITE_SECONDS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-ram-first"},
        {"--no-cache-tier-ram-first"},
        string_format("[ram-first] the RAM tier serves restores and keeps its entries; the disk tier is written only "
            "by a periodic checkpointer (--cache-tier-disk-interval-s), before a RAM eviction and at shutdown. Replaces "
            "--cache-tier-idle-write-seconds, which released the RAM copy once written (default: %s)",
            params.cache_ram_first ? "on" : "off"),
        [](common_params & params, bool value) {
            params.cache_ram_first = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RAM_FIRST").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-disk-interval-s"}, "N",
        string_format("[ram-first] an interactive conversation whose state has not reached the disk for N seconds "
            "is written there, from its seat or from the RAM tier, which keeps its copy. 0 = only at eviction and "
            "shutdown (default: %d)", params.cache_disk_interval_s),
        [](common_params & params, int value) {
            params.cache_disk_interval_s = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_DISK_INTERVAL_S").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-disk-batch-interval-s"}, "N",
        string_format("[ram-first] the same for batch/background requests (X-Llama-Priority). 0 = never "
            "periodically (default: %d)", params.cache_disk_batch_interval_s),
        [](common_params & params, int value) {
            params.cache_disk_batch_interval_s = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_DISK_BATCH_INTERVAL_S").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-batch-drop"},
        {"--no-cache-tier-batch-drop"},
        string_format("[ram-first] a batch conversation the RAM tier evicts is dropped instead of written to disk; "
            "its next turn re-prefills (default: %s)", params.cache_batch_drop ? "on" : "off"),
        [](common_params & params, bool value) {
            params.cache_batch_drop = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_BATCH_DROP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-ram-min-free-mib"}, "N",
        string_format("[ram-first] the RAM tier's budget follows the host: while MemAvailable is under N MiB it "
            "shrinks, writing what it evicts, and it grows back toward --cache-ram when memory returns. "
            "0 = a fixed budget (default: %d)", params.cache_ram_min_free_mib),
        [](common_params & params, int value) {
            params.cache_ram_min_free_mib = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RAM_MIN_FREE_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-restore-min-tokens"}, "N",
        string_format("[restore-min] a cached entry is restored only if it resumes the request at a depth of at least N "
            "tokens; a shallower match prefills instead. On a hybrid model a shared chat preamble matches every "
            "request at a few tokens and its restore reads whole checkpoint states. 0 = any depth (default: %d)",
            params.cache_restore_min_tokens),
        [](common_params & params, int value) {
            params.cache_restore_min_tokens = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RESTORE_MIN_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-restore-ckpt-lcp"},
        {"--no-cache-tier-restore-ckpt-lcp"},
        string_format("[restore-lcp] a restore that resumes below the record's tip reads only the checkpoint state it "
            "resumes from, not every state the record names (default: %s)",
            params.cache_restore_ckpt_lcp ? "on" : "off"),
        [](common_params & params, bool value) {
            params.cache_restore_ckpt_lcp = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RESTORE_CKPT_LCP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-disk-batch-shutdown"},
        {"--no-cache-tier-disk-batch-shutdown"},
        string_format("[ram-first] a graceful shutdown writes batch conversations too; off = they are not "
            "written (default: %s)", params.cache_disk_batch_shutdown ? "on" : "off"),
        [](common_params & params, bool value) {
            params.cache_disk_batch_shutdown = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_DISK_BATCH_SHUTDOWN").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-batch-active-s"}, "N",
        string_format("[ram-first] a batch entry used within N seconds belongs to a running session and is evicted "
            "after the idle batch entries, before any interactive one (default: %d)", params.cache_batch_active_s),
        [](common_params & params, int value) {
            params.cache_batch_active_s = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_BATCH_ACTIVE_S").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-disk-mib-per-s"}, "N",
        string_format("[ram-first] periodic writes are paced to N MiB/s on average; evictions and shutdown are "
            "not. 0 = no cap (default: %d)", params.cache_disk_mib_per_s),
        [](common_params & params, int value) {
            params.cache_disk_mib_per_s = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_DISK_MIB_PER_S").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-disk-direct"},
        {"--no-cache-tier-disk-direct"},
        string_format("write disk-tier records with O_DIRECT, falling back to a buffered write where the "
            "filesystem refuses it (default: %s)", params.cache_disk_direct ? "on" : "off"),
        [](common_params & params, bool value) {
            params.cache_disk_direct = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_DISK_DIRECT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-ckpt-tokens"}, "N",
        string_format("[wear] how often a new checkpoint state may be written to the disk tier, in tokens past "
            "the deepest one the conversation already holds there. On a hybrid model the state is one position, "
            "so every turn that grows the conversation makes a new state and writing it costs the whole state "
            "again; measured with --lv 4, a continuing conversation only ever resumes from the NEWEST checkpoint "
            "(4 of 4 resumes at depth 0), so the positions between are bytes nobody reads. -1 = with every record "
            "(default: %d); 0 = only when the conversation is evicted; N = at most every N tokens. A checkpoint "
            "state the store already holds is named rather than rewritten, whatever this says",
            params.cache_ckpt_tokens),
        [](common_params & params, int value) {
            if (value < -1) {
                throw std::invalid_argument("cache-ckpt-tokens must be -1 (every record), 0 (only at eviction) "
                                            "or a positive distance");
            }
            params.cache_ckpt_tokens = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_CKPT_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-ckpt-trail-keep"}, "N",
        string_format("[wear] hold a superseded record's checkpoint states for the longer record that replaced it, "
            "up to N states, newest first. A record that dies is the only namer of what it named, so those states "
            "become punchable and the conversation's next record writes the same state again to name the depth - a "
            "full state of bytes, for a depth the store had. The pin holds them until a record names the depth "
            "itself and then lets go, so the extra disk occupancy is N states per live conversation. "
            "Coverage is unchanged: the same depths are named. 0 = a state lives only while a live record names it "
            "(default: %d)",
            params.cache_ckpt_trail_keep),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-ckpt-trail-keep must be 0 (off) or a positive count");
            }
            params.cache_ckpt_trail_keep = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_CKPT_TRAIL_KEEP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-ckpt-interval-names"},
        {"--no-cache-tier-ckpt-interval-names"},
        string_format("[wear] with --cache-tier-ckpt-tokens closed, a record still names the checkpoint states the store "
            "already holds, instead of naming none. Naming a state the store holds writes no bytes, so the interval "
            "stays a write cadence and the record keeps the resume points it could have had. (default: %s)",
            params.cache_ckpt_interval_names ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_ckpt_interval_names = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_CKPT_INTERVAL_NAMES").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-wt-trail-keep"}, "N",
        string_format("[wear] a whole-state record that supersedes a grouped one of the same conversation holds the "
            "superseded record's row groups, up to N of them. A whole state covers those rows inside its own file but "
            "names no window list, so the record that dies was their only namer: the next punch takes the bytes, and "
            "the seat still writing the conversation - whose cursor names exactly those windows - finds them gone and "
            "re-extracts every one out of its own KV, writing the same rows a second time. The hold costs references, "
            "not bytes: the windows held are the ones that next record names anyway. The list is held whole or not at "
            "all, since a hole anywhere in it restarts the whole list. 0 = a row group lives only while a record names "
            "it (default: %d)",
            params.cache_wt_trail_keep),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-wt-trail-keep must be 0 (off) or a positive count");
            }
            params.cache_wt_trail_keep = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_WT_TRAIL_KEEP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-near-superseded"}, "PCT",
        string_format("[near-superseded] a snapshot is a stale depth of a longer record of the same conversation "
            "when that record covers at least PCT%% of its own tokens: a client that re-tokenizes the reply it "
            "re-sends leaves turn N's record 99%% shared with turn N+1's and not a prefix of it, so an exact-prefix "
            "test finds almost nothing and every depth of every conversation stays on disk. Such a snapshot is "
            "dropped first under --cache-tier-disk-mib and reaped at startup, even under budget; a restore of its prompt "
            "still runs, from the longer record, and re-prefills only the tail past the shared prefix. 0 = off, "
            "exact prefixes only (default: %d)",
            params.cache_near_superseded_pct),
        [](common_params & params, int value) {
            if (value < 0 || value > 100) {
                throw std::invalid_argument("cache-near-superseded must be 0 (off) or a percentage up to 100");
            }
            params.cache_near_superseded_pct = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_NEAR_SUPERSEDED").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-near-superseded-min-tokens"}, "N",
        string_format("[near-superseded] and at least N of the older snapshot's tokens must be covered, so two short "
            "prompts that begin alike are not one conversation. 0 = no floor (default: %d)",
            params.cache_near_superseded_min_tokens),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-near-superseded-min-tokens must be 0 (no floor) or positive");
            }
            params.cache_near_superseded_min_tokens = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_NEAR_SUPERSEDED_MIN_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-near-superseded-report"},
        {"--no-cache-tier-near-superseded-report"},
        string_format("[near-superseded] print what the startup scan would reap from every --cache-tier-dir, per "
            "directory, and exit: headers are read and nothing is unlinked, renamed or opened for writing. (default: "
            "%s)", params.cache_near_superseded_report ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_near_superseded_report = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_NEAR_SUPERSEDED_REPORT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-record-at-tip"},
        {"--no-cache-tier-record-at-tip"},
        string_format("[wear] the reply-end record covers the conversation's tip (rows past the last whole window "
            "included), so the release that follows a second later adopts that file instead of writing the same "
            "conversation again - one record per turn instead of two. The release has always been the better of the "
            "two (deeper, with the tail); this makes the reply-end write be it. (default: %s)",
            params.cache_record_at_tip ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_record_at_tip = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RECORD_AT_TIP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-model-key"}, "{path,content,portable}",
        "[shard] what the cache key names the model by: its path and mtime, or its content (GGUF headers and "
        "sampled tensor bytes, or a <model>.cache-id sidecar). portable is content plus the --shard files, without "
        "the context size and slot count, so boxes of different memory sizes share records. Records written under "
        "the path key stay readable (default: path)",
        [](common_params & params, const std::string & value) {
            if (value != "path" && value != "content" && value != "portable") {
                throw std::invalid_argument("cache-model-key must be path, content or portable");
            }
            params.cache_model_key = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_MODEL_KEY").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-key-legacy-ctx"}, "N[,N...]",
        "[shard] read the records written under the content key of a unified pool of N cells, from before the key "
        "named the seat window instead of the pool size. Repeatable or comma separated; every box of a fleet lists "
        "every pool size its peers ran, so a resize never hides a record (default: none)",
        [](common_params & params, const std::string & value) {
            std::stringstream ss(value);
            std::string       item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) {
                    params.cache_key_legacy_ctx.push_back(std::stoi(item));
                }
            }
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_KEY_LEGACY_CTX").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-serve"}, "HOST:PORT",
        "[shard] serve this box's cache records read-only to peers on HOST:PORT (bind it to a private link). "
        "Repeatable. Requires --slot-save-path",
        [](common_params & params, const std::string & value) {
            params.cache_serve.push_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-serve-ingest"},
        "[shard] the --cache-tier-serve endpoints also accept records a reader forwards for conversations it restored "
        "from here, so this box stays their only writer (default: disabled)",
        [](common_params & params) {
            params.cache_serve_ingest = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-serve-advertise"}, "URL",
        "[shard] the URL another box reaches this box's records on when the listener is not the address to tell it: "
        "llama-cache-serve holds the public address and this server keeps the writes on loopback. Names "
        "X-Cache-Owner-Now (default: the first --cache-tier-serve address)",
        [](common_params & params, const std::string & value) {
            params.cache_serve_advertise = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-url"}, "URL",
        "[shard] another box's --cache-tier-serve endpoint (http://HOST:PORT). Its records are matched on a miss and "
        "restored by streaming them into RAM; nothing of them is written here. Repeatable",
        [](common_params & params, const std::string & value) {
            params.cache_peer_url.push_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-forward"},
        "[shard] a conversation restored from a --cache-tier-peer-url box keeps that box as its writer: its records are "
        "forwarded there instead of written here (default: disabled)",
        [](common_params & params) {
            params.cache_peer_forward = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-ckpt"}, "N",
        "[shard] a restore from another box fetches only the N deepest checkpoint states its record names; a turn "
        "that continues the conversation resumes at the tip. -1 = all (default: 1)",
        [](common_params & params, int value) {
            params.cache_peer_ckpt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-mbps"}, "N",
        "[shard] the MB/s this box's fetches and forwards may use between boxes, so a transfer leaves the link and "
        "the disks to the requests being served. 0 = no cap (default: 0)",
        [](common_params & params, int value) {
            params.cache_peer_mbps = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-ckpt-lcp"},
        "[shard] a restore from another box fetches the checkpoint states at or below where the request leaves the "
        "record (the state the resume needs), not the deepest ones (default: disabled)",
        [](common_params & params) {
            params.cache_peer_ckpt_lcp = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-whole"},
        "[shard] whole-state records (a model with no row groups, e.g. DeepSeek V4) follow the shard rules too: "
        "write-through goes to the conversation's owner, a takeover writes its tip record here and releases the old "
        "copy, and a staged fetch takes --cache-tier-peer-ckpt-lcp states (default: disabled)",
        [](common_params & params) {
            params.cache_peer_whole = true;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_PEER_WHOLE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-fallback"},
        "[shard] when the owner does not take a forwarded record (down, timeout, refused), write the conversation "
        "here and become its owner; replies for it carry X-Cache-Owner-Now (default: disabled)",
        [](common_params & params) {
            params.cache_peer_fallback = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-wire-zstd"},
        "[wire] byte-shuffle + zstd-1 on record fetches between boxes, negotiated per request: this box asks for "
        "it and serves it. Disk formats do not change (default: disabled)",
        [](common_params & params) {
            params.cache_wire_zstd = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-streams"}, "N",
        "[stripe] a remote read past 16 MiB runs as N parallel range requests (default: 1)",
        [](common_params & params, int value) {
            params.cache_peer_streams = std::max(1, std::min(value, 32));
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-read-workers"}, "N",
        "[read-workers] a restore reads its row groups with N threads that each take the next group, whatever pack it "
        "is in. 0 = one thread per pack file, which reads about one group at a time when a record spans many packs "
        "(default: 0)",
        [](common_params & params, int value) {
            params.cache_read_workers = std::max(0, std::min(value, 64));
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-alt"}, "BASE,ALT[,ALT]",
        "[stripe] more URLs of the --cache-tier-peer-url BASE (its LAN address, a relay): fetches are spread over all of "
        "them by measured throughput. An ALT ending in @N carries at most N requests at once and is used past that "
        "only when every other path is down (a LAN that also carries client streams). Repeatable",
        [](common_params & params, const std::string & value) {
            params.cache_peer_alt.push_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-peer-forward-batch-mib"}, "N",
        "[shard] forwarded rows and checkpoint states go to the owner in bodies of at most N MiB, the record in one "
        "of its own, so the owner never holds a whole conversation in RAM. 0 = one body (default: 0)",
        [](common_params & params, int value) {
            params.cache_peer_forward_batch_mib = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-tip-resume"},
        {"--no-cache-tier-tip-resume"},
        "[tip-resume] every record of a hybrid/recurrent model keeps one state below its tip, whatever "
        "--cache-tier-ckpt-tokens decided: a request that ends at the tip (an identical resend) resumes there instead of "
        "re-prefilling from 0. Costs one state per record the store does not hold yet (default: enabled)",
        [](common_params & params, bool value) {
            params.cache_tip_resume = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-tip-records"},
        "[tip] write a record at the conversation's tip at the end of a reply and once a seated conversation is "
        "idle, while the disk writes of the last --cache-tier-tip-window-s stay under --cache-tier-tip-budget-mib "
        "(default: disabled)",
        [](common_params & params) {
            params.cache_tip_records = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-tip-budget-mib"}, "N",
        string_format("[tip] tip records stop once the tier wrote N MiB in the window (default: %d)",
            params.cache_tip_budget_mib),
        [](common_params & params, int value) {
            params.cache_tip_budget_mib = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-tip-window-s"}, "N",
        string_format("[tip] the window the tip budget counts over, in seconds (default: %d)",
            params.cache_tip_window_s),
        [](common_params & params, int value) {
            params.cache_tip_window_s = std::max(1, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-tip-mib-per-token"}, "X",
        "[tip] tip records also stop once the window wrote more than X MiB per token processed. 0 = off (default: 0)",
        [](common_params & params, const std::string & value) {
            params.cache_tip_mib_per_token = std::max(0.0f, std::stof(value));
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-tip-idle-s"}, "N",
        string_format("[tip] a seated conversation idle this long gets a tip record (default: %d)",
            params.cache_tip_idle_s),
        [](common_params & params, int value) {
            params.cache_tip_idle_s = std::max(1, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-covered-release"},
        {"--no-cache-tier-covered-release"},
        string_format("[wear] a release whose conversation the disk already covers writes only the rows past its "
            "record, and nothing at all when the record is as long: the state a span cannot carry plus the windows "
            "the record does not name. Off, every release copies the state whole however much of it is on disk, "
            "and the tier writes that copy out again whole when it evicts it. (default: %s)",
            params.cache_covered_release ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_covered_release = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_COVERED_RELEASE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-respell"},
        {"--no-cache-tier-respell"},
        string_format("[wear] a returning prompt whose tokens diverge from the cached sequence inside the reply the "
            "record already carries, while the two spellings say the same bytes, takes the cached spelling and "
            "tokenizes only the text past it. The prompt then extends the record instead of branching off it: the "
            "release writes only the rows past that record, and the record is reaped when the new one lands. The "
            "prompt is never changed in what it says - the respelled tokens detokenize to the bytes the client sent - "
            "and a prompt sent as token ids, a prompt with media, or one whose reply holds a control token is left "
            "as sent. (default: %s)",
            params.cache_respell ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_respell = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RESPELL").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-respell-control"},
        {"--no-cache-tier-respell-control"},
        string_format("[wear] a respell may take a cached run that holds control or end-of-generation tokens when "
            "the re-sent prompt spells the same token at the same position. A reply is bounded by exactly those "
            "tokens, so a re-render that says the same bytes as the model's own reply - the client sent back its "
            "text verbatim and only the tokenizer splits it differently - is otherwise refused whole, and the turn "
            "re-prefills from the nearest checkpoint. The take still stops before the first control token the "
            "prompt does not spell the same way, so text that looks like a control token is never taken for one. "
            "(default: %s)",
            params.cache_respell_control ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_respell_control = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RESPELL_CONTROL").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-hold-tip"},
        {"--no-cache-tier-hold-tip"},
        string_format("[wear] keep a conversation's newest prompt-end and reply-end state in host RAM and write it "
            "only when the conversation leaves RAM: an eviction, --cache-tier-idle-write-seconds, an unload or a "
            "shutdown. Agent turns arrive seconds apart, so most of those states are superseded by the next turn "
            "before anything reads them, and a write per turn is a record that dies unread. Interval states "
            "(--cache-tier-ckpt-tokens) keep their cadence. A crash loses the states still held in RAM: one "
            "--cache-tier-ckpt-tokens interval of re-prefill per live conversation that already has a record, and "
            "everything a conversation that has not written its first record yet had. Needs --cache-ram for the "
            "state to be held in. (default: %s)",
            params.cache_hold_tip ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_hold_tip = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_HOLD_TIP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-spill-grouped"},
        {"--no-cache-tier-spill-grouped"},
        string_format("[wear] a conversation written from the RAM tier (an eviction, the idle write) is split into the "
            "same row groups a seat writes, by position, and the record names them: rows the packs already hold are "
            "not written again, so a long conversation costs its new rows per turn instead of its whole state. The "
            "record is the grouped record a seat writes, so nothing new is read. Off: the whole state in one file "
            "(default: %s)",
            params.cache_spill_grouped ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_spill_grouped = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_SPILL_GROUPED").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-chunk-tokens"}, "N",
        string_format("[cache-pack] write prefill row-group chunks only for a prompt of at least N tokens. A "
            "chunk is rows a later record would name anyway, so below some size it is a second copy of a "
            "conversation that fits in one record. -1 = no threshold, every prefill chunks as it always has "
            "(default: %d); 0 = never chunk, so rows reach the disk only with a record. Requires "
            "--cache-tier-group-tokens", params.cache_chunk_tokens),
        [](common_params & params, int value) {
            if (value < -1) {
                throw std::invalid_argument("cache-chunk-tokens must be -1 (no threshold), 0 (never) or a "
                                            "positive size");
            }
            params.cache_chunk_tokens = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_CHUNK_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-wt-permit-mib"}, "N",
        string_format("[cache-wt] host MiB the write-through writer may stage at once; past it a chunk is "
            "skipped, never waited on. A deep conversation's unwritten rows are gigabytes - 3.4 GiB at 100k "
            "tokens on a 180B - and a permit under that refuses its grouped record, so the eviction writes a "
            "whole-state copy nothing reads instead. 0 = RAM/128 clamped to 128..8192 MiB (default: %d). "
            "Requires --slot-save-path", params.cache_wt_permit_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-wt-permit-mib must be non-negative");
            }
            params.cache_wt_permit_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_WT_PERMIT_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-stage-mib"}, "N",
        string_format("[mover] host RAM the mover's staged reads may hold at once (default: %d = an eighth of "
            "--cache-ram clamped to 64 MiB .. 2 GiB). A record bigger than the whole budget, or one that arrives when "
            "it is full, is read on the loop instead - slower for everyone, never a failure",
            params.cache_stage_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--cache-tier-stage-mib must be >= 0");
            }
            params.cache_stage_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_TIER_STAGE_MIB"));
    add_opt(common_arg(
        {"--restore-install-share"}, "PCT",
        "[install-share] a sliced restore may take PCT percent of the loop pass before its slice, so it advances with "
        "wall time while other seats run long passes (prefill chunks). The read ahead (--restore-prefetch-mib, the "
        "ring) bounds what one slice can install. 0 = the flat --restore-install-slice-ms only (default: 0)",
        [](common_params & params, int value) {
            if (value < 0 || value > 90) {
                throw std::invalid_argument("--restore-install-share must be 0..90");
            }
            params.restore_install_share = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_RESTORE_INSTALL_SHARE"));
    add_opt(common_arg(
        {"--restore-prefetch-mib"}, "N",
        "[row-prefetch] a restore deferred for pool cells reads its row groups into a fixed arena of N MiB while it "
        "waits, so the install starts on rows in memory once the cells are granted. 0 = the rows are read after the "
        "grant (default: 0)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--restore-prefetch-mib must be non-negative");
            }
            params.restore_prefetch_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_RESTORE_PREFETCH_MIB"));
    add_opt(common_arg(
        {"--mem-plan-margin-mib"}, "N",
        "[mem-plan] once a minute, log the KV cost per pool cell, the lowest MemAvailable since start (sampled each "
        "second) and the -c that would have left N MiB available at that low point. Logging only, -c is not changed. "
        "0 = off (default: 0)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--mem-plan-margin-mib must be non-negative");
            }
            params.mem_plan_margin_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_PLAN_MARGIN_MIB"));
    add_opt(common_arg(
        {"--mem-static"},
        "[mem-static] make every speed buffer once at load, at its cap, prefaulted and locked: the state arena "
        "(exact runs, strict), the shared group-read buffers, the row prefetch arena, and the device pools through a "
        "full-ubatch warmup. A full buffer is \"not now\" (a skipped checkpoint, a waiting restore, a deferred read), "
        "never an allocation. Needs --pool-static and --seq-max: the cells and the sequence ids are paid for at load "
        "(default: off)",
        [](common_params & params) {
            params.mem_static = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_STATIC"));
    add_opt(common_arg(
        {"--state-arena-mib"}, "N",
        "[mem-static] the state arena in MiB (checkpoints, cache entries, write staging, restore states). "
        "-1 = LLAMA_STATE_BUF_ARENA_MIB (default: -1)",
        [](common_params & params, int value) {
            params.state_arena_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_STATE_ARENA_MIB"));
    add_opt(common_arg(
        {"--read-buf-mib"}, "N",
        "[mem-static] the shared group-read buffers in MiB, one region. -1 = the readers' cap, LLAMA_SERVER_L2_RINGS x "
        "LLAMA_SERVER_L2_RING_MIB (default: -1)",
        [](common_params & params, int value) {
            params.read_buf_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_READ_BUF_MIB"));
    add_opt(common_arg(
        {"--mem-plan"},
        "[mem-plan] size the KV pool from memory: after the weights are in and the fixed buffers are made, -c is "
        "MemAvailable less --mem-plan-margin-mib, the context's fixed cost and the server's capped buffers, divided by "
        "the bytes per cell, in steps of 4096 and capped by the device's free memory. A -c given is a ceiling. The "
        "plan is logged as one block; a start whose plan does not hold the fixed seats (--parallel) at the per-slot "
        "cap is refused. Implies --mem-static (default: off)",
        [](common_params & params) {
            params.mem_plan   = true;
            params.mem_static = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_PLAN"));
    add_opt(common_arg(
        {"--mem-plan-pools-mib"}, "N",
        "[mem-plan] device pools the first ubatches grow (scratch, MoE f16, BLAS workspace), which a dry run does not "
        "see. -1 = 1280 with a GPU, 0 without (default: -1)",
        [](common_params & params, int value) {
            params.mem_plan_pools_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_PLAN_POOLS_MIB"));
    add_opt(common_arg(
        {"--mem-plan-kept-graph-mib"}, "N",
        "[mem-plan] host memory per graph a context keeps by batch shape (LLAMA_GRAPH_WIDTH_CACHE), counted at the "
        "cap for the target and the draft context. -1 = the graph's meta buffer plus 512 B per node for its "
        "scheduler (default: -1)",
        [](common_params & params, int value) {
            params.mem_plan_kept_graph_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_PLAN_KEPT_GRAPH_MIB"));
    add_opt(common_arg(
        {"--mem-plan-graph-map-mib"}, "N",
        "[mem-plan] memory per captured target graph in the device graph map, counted at GGML_CUDA_GRAPH_MAX per "
        "context; a draft context's graphs are scaled by their node count. -1 = 11 (default: -1)",
        [](common_params & params, int value) {
            params.mem_plan_graph_map_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_PLAN_GRAPH_MAP_MIB"));
    add_opt(common_arg(
        {"--mem-plan-measured"}, "PATH",
        "[mem-plan] the file the load-time warm-up's measurements are kept in for the next start of the same shape "
        "(touched host pages per kept graph, device pools): the plan runs before the context exists and reads it "
        "instead of estimating. Empty = mem-plan-measured.txt under --slot-save-path, and without that nothing is kept",
        [](common_params & params, const std::string & value) {
            params.mem_plan_measured = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_PLAN_MEASURED"));
    add_opt(common_arg(
        {"--mem-plan-heap-mib"}, "N",
        "[mem-plan] host memory the request path grows into after the load: the glibc arenas of the HTTP and worker "
        "threads, their stacks and the per-request buffers no cap names. The audit line's lowest MemAvailable less the "
        "predicted floor is this figure measured. 0 = not counted (default: 512)",
        [](common_params & params, int value) {
            params.mem_plan_heap_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEM_PLAN_HEAP_MIB"));
    add_opt(common_arg(
        {"--restore-peer-wait-ms"}, "N",
        "[peer-wait] a sliced restore whose peer stops answering mid-read keeps the rows it installed and waits up to N "
        "ms for the peer to answer again, capped by the priced exit's bound when there is one. 0 = the restore is rolled "
        "back and the prompt prefilled at the first failed read (default: 0)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--restore-peer-wait-ms must be non-negative");
            }
            params.restore_peer_wait_ms = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_RESTORE_PEER_WAIT_MS"));
    add_opt(common_arg(
        {"--restore-install-slice-ms"}, "N",
        string_format("[restore-slice] install a grouped restore in slices of at most N ms of install work per loop "
            "pass, so the seats that are generating decode between them. The restoring seat stays out of the batch "
            "until its install is complete, like a record still being read. 0 = install it in one blocking call "
            "(default: %d)", params.restore_install_slice_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--restore-install-slice-ms must be non-negative");
            }
            params.restore_install_slice_ms = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_RESTORE_INSTALL_SLICE_MS"));
    add_opt(common_arg(
        {"--cache-tier-restore-unit-mib"}, "N",
        string_format("[cache-restore] read a spilled prompt-cache state back in units of N MiB, yielding to "
            "the task queue between them so a long restore does not hold the server thread. 0 = read it in one "
            "go (default: %d). Requires --slot-save-path", params.cache_restore_unit_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-restore-unit-mib must be non-negative");
            }
            params.cache_restore_unit_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_RESTORE_UNIT_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-degrade-keep-draft"},
        {"--no-cache-tier-degrade-keep-draft"},
        string_format("[cache-ladder] keep an entry's MTP draft state through the rung that sheds RAM (default: %s). "
            "The draft's rows are only ever written by decoding the tokens they stand for, so an entry that gives it "
            "up writes a record that restores a seat which cannot speculate for the rest of the conversation. Off "
            "buys the RAM back at that price. Requires --slot-save-path",
            params.cache_degrade_keep_draft ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_degrade_keep_draft = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_DEGRADE_KEEP_DRAFT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-spill-checkpoint-mib"}, "N",
        string_format("[cache-grid] spill an entry's newest context checkpoints with their state, up to N MiB "
            "per entry, so a conversation that comes back from disk has a point below the tip of its state to "
            "resume at - a regeneration after a restart reuses instead of prefilling. 0 = metadata only "
            "(default: %d). Requires --slot-save-path", params.cache_spill_ckpt_mib),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-spill-checkpoint-mib must be non-negative");
            }
            params.cache_spill_ckpt_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_SPILL_CHECKPOINT_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-carry-ckpt-trail"},
        {"--no-cache-tier-carry-ckpt-trail"},
        string_format("[cache-trail] carry the checkpoint states a record names but the local store does not hold yet, "
            "newest first, under --cache-tier-spill-checkpoint-mib and the count cap (default: %s). Off keeps the newest "
            "state's bytes and NAMES only the older ones this store already holds, which is fewer bytes per record "
            "but leaves a conversation that a peer built one state below where its client rewrote the tail",
            params.cache_carry_ckpt_trail ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_carry_ckpt_trail = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_CARRY_CKPT_TRAIL").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-shed-unwritten-ckpt"},
        {"--no-cache-tier-shed-unwritten-ckpt"},
        string_format("[budget] let --cache-ram give back a checkpoint state no record carries, from an entry whose "
            "record is already on disk, rather than refuse the next conversation (default: %s). The conversation still "
            "restores, at its tip or at the nearest depth a record names; a client that diverges below the remaining "
            "depths re-prefills from there, which is the trade this flag buys",
            params.cache_shed_unwritten_ckpt ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_shed_unwritten_ckpt = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_SHED_UNWRITTEN_CKPT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--host-ram-budget-mib"}, "N",
        string_format("[host-ram] a ceiling in MiB on everything the server maps for state: the prompt cache, "
            "the slot and registry checkpoints, the suspended generations' copies, and the freed slabs still mapped "
            "(live + pooled + staging, the figures the [mem] line prints). Over it the cache gives back what a "
            "record already holds, and the oldest suspended generation is written down and dropped. "
            "0 = off (default: %d)",
            params.host_ram_budget_mib),
        [](common_params & params, int value) {
            params.host_ram_budget_mib = value;
        }
    ).set_env("LLAMA_ARG_HOST_RAM_BUDGET_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--seq-registry-mib"}, "N",
        string_format("[registry-budget] a ceiling in MiB on what the sequence registry keeps in RAM for conversations "
            "off their seat: their prompt tokens and the state slabs of their checkpoints. Over it the least "
            "valuable finished conversation is evicted through the prompt cache, as id or cell pressure would. "
            "0 = off (default: %d)", params.seq_registry_mib),
        [](common_params & params, int value) {
            params.seq_registry_mib = value;
        }
    ).set_env("LLAMA_ARG_SEQ_REGISTRY_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-tier-pin-preamble"},
        {"--no-cache-tier-pin-preamble"},
        string_format("[preamble] take a context checkpoint at the first user turn's start and pin it, so it survives "
            "thinning and the count cap (default: %s). That depth is the end of the system/tools preamble, which a "
            "client sends again with every conversation: a request that shares only the preamble - a compaction, a "
            "new thread on the same prompt - resumes there instead of re-prefilling it",
            params.cache_pin_preamble ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_pin_preamble = value;
        }
    ).set_env("LLAMA_ARG_CACHE_TIER_PIN_PREAMBLE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-salt"},
        {"--no-cache-salt"},
        string_format("[salt] take a request's `cache_salt`: its prompt shares no prefix - seat, prompt cache or disk "
            "record - with a prompt of another salt or of none (default: %s). Off, the field is ignored",
            params.cache_salt ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_salt = value;
        }
    ).set_env("LLAMA_ARG_CACHE_SALT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--prompt-logprobs-rows"}, "N",
        string_format("[prompt-logprobs] for measuring: a request's `prompt_logprobs` (0-20 alternatives) scores up "
            "to the last N prompt rows it computes, read as the server reads any prompt. Reserves N more output rows "
            "(N x n_vocab floats on host and device); a scored request samples on the host. 0 = off (default: %d)",
            params.prompt_logprobs_rows),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--prompt-logprobs-rows must be >= 0");
            }
            params.prompt_logprobs_rows = value;
        }
    ).set_env("LLAMA_ARG_PROMPT_LOGPROBS_ROWS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--boot-digest"}, "N",
        string_format("[boot-digest] after the model loads, decode fixed windows (1-16 rows in one sequence, 2-16 over "
            "two, 17-32 over four) N times and log the SHA-256 of the logits of each sequence's last rows, as many as "
            "a verify round reads: two boots of the same build that log the same digests computed the same bits. "
            "0 = off (default: %d)", params.boot_digest),
        [](common_params & params, int value) {
            if (value < 0 || value > 50) {
                throw std::invalid_argument("--boot-digest must be in [0, 50]");
            }
            params.boot_digest = value;
        }
    ).set_env("LLAMA_ARG_BOOT_DIGEST").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--expert-tap"}, "N",
        string_format("[expert-tap] debug: read every MoE layer's expert picks of the target and log, every N decodes, "
            "the mean distinct experts a layer by window rows (1-64). It sets an eval callback, so graphs run in "
            "pieces, uncaptured and unfused: slow. 0 = off (default: %d)", params.expert_tap),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--expert-tap must be >= 0");
            }
            params.expert_tap = value;
        }
    ).set_env("LLAMA_ARG_EXPERT_TAP").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--state-buf-pool-max-mib"}, "N",
        string_format("[state-buf-pool] freed state-buffer slabs, kept mapped and mlocked for reuse, above N MiB are "
            "unmapped back to the OS on the server's periodic pass. 0 = off, the pool keeps up to "
            "LLAMA_STATE_BUF_POOL_MIB (default: %d)", params.state_buf_pool_max_mib),
        [](common_params & params, int value) {
            params.state_buf_pool_max_mib = value;
        }
    ).set_env("LLAMA_ARG_STATE_BUF_POOL_MAX_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--slots-live-ms"}, "N",
        string_format("[fast-read] rebuild the per-slot JSON that /slots answers with while the loop is busy at most every "
            "N ms instead of after every loop pass; a slot starting or finishing still rebuilds it. 0 = every pass (default: %d)",
            params.slots_live_ms),
        [](common_params & params, int value) {
            params.slots_live_ms = std::max(0, value);
        }
    ).set_env("LLAMA_ARG_SLOTS_LIVE_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--state-buf-pool-idle-seconds"}, "N",
        string_format("[state-buf-pool] a freed state-buffer slab that no save has reused for N seconds is unmapped "
            "back to the OS, whatever the byte cap. 0 = off (default: %d)", params.state_buf_pool_idle_s),
        [](common_params & params, int value) {
            params.state_buf_pool_idle_s = value;
        }
    ).set_env("LLAMA_ARG_STATE_BUF_POOL_IDLE_SECONDS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-cdisk", "--cache-disk"}, "PATH",
        "experimental: directory of the disk prompt cache: the prompts that are dropped from the RAM cache are saved there and loaded back when needed, also after a restart (default: disabled, requires cache-ram)",
        [](common_params & params, const std::string & value) {
            if (!fs_is_directory(value)) {
                throw std::invalid_argument("not a directory: " + value);
            }
            params.cache_disk_path = value;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-disk-max-size"}, "N",
        string_format("set the maximum size of the disk prompt cache directory in MiB, the oldest files are removed first (default: %d, -1 - no limit)", params.cache_disk_max_size_mib),
        [](common_params & params, int value) {
            if (value == 0 || value < -1) {
                throw std::invalid_argument("cache-disk-max-size must be positive or -1 (no limit)");
            }
            params.cache_disk_max_size_mib = value;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK_MAX_SIZE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cache-disk-min-tokens"}, "N",
        string_format("minimum number of tokens for a prompt to be saved to the disk prompt cache, and to gain when one is loaded, fewer tokens are faster to process again than to load (default: %d)", params.cache_disk_min_tokens),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("cache-disk-min-tokens must be non-negative");
            }
            params.cache_disk_min_tokens = value;
        }
    ).set_env("LLAMA_ARG_CACHE_DISK_MIN_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-kvu", "--kv-unified"},
        {"-no-kvu", "--no-kv-unified"},
        "use single unified KV buffer shared across all sequences (default: enabled if number of slots is auto)",
        [](common_params & params, bool value) {
            params.kv_unified = value;
        }
    ).set_env("LLAMA_ARG_KV_UNIFIED").set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_PERPLEXITY, LLAMA_EXAMPLE_BATCHED, LLAMA_EXAMPLE_BENCH, LLAMA_EXAMPLE_PARALLEL, LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_FIT_PARAMS}));
    add_opt(common_arg(
        {"--kv-vmm"},
        {"--no-kv-vmm"},
        "reserve the KV cache's address range, so growing it maps pages behind the same addresses instead of copying\n"
        "every live row into a second set of buffers (CUDA only, off by default, needs a unified cache and -fa on)",
        [](common_params & params, bool value) {
            params.kv_vmm = value;
        }
    ).set_env("LLAMA_ARG_KV_VMM").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--kv-offload-dir"}, "DIR",
        "keep the K/V of sparse attention layers in a file in DIR, mapped to host memory (errors on unsupported models; Linux and macOS only, default: off)",
        [](common_params & params, const std::string & value) {
            params.kv_offload_dir = value;
        }
    ).set_env("LLAMA_ARG_KV_OFFLOAD_DIR"));
    add_opt(common_arg(
        {"--cache-idle-slots"},
        {"--no-cache-idle-slots"},
        "save idle slots to the prompt cache on new task, and clear them when using unified KV (default: enabled, requires cache-ram)",
        [](common_params & params, bool value) {
            params.cache_idle_slots = value;
        }
    ).set_env("LLAMA_ARG_CACHE_IDLE_SLOTS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--kv-unified-preempt"},
        {"--no-kv-unified-preempt"},
        string_format("upstream KV preemption: when the unified KV cache is full, pause the newest request and recompute it later. Not used by this server, which admits batches against the pool's free cells and suspends a slot instead (default: %s)", params.kv_unified_preempt ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.kv_unified_preempt = value;
        }
    ).set_env("LLAMA_ARG_KV_UNIFIED_PREEMPT").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--context-shift"},
        {"--no-context-shift"},
        string_format("whether to use context shift on infinite text generation (default: %s)", params.ctx_shift ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.ctx_shift = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_IMATRIX, LLAMA_EXAMPLE_PERPLEXITY}).set_env("LLAMA_ARG_CONTEXT_SHIFT"));
    add_opt(common_arg(
        {"--chunks"}, "N",
        string_format("max number of chunks to process (default: %d, -1 = all)", params.n_chunks),
        [](common_params & params, int value) {
            params.n_chunks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX, LLAMA_EXAMPLE_PERPLEXITY, LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg({ "-fa", "--flash-attn" }, "[on|off|auto]",
                       string_format("set Flash Attention use ('on', 'off', or 'auto', default: '%s')",
                                     llama_flash_attn_type_name(params.flash_attn_type)),
                       [](common_params & params, const std::string & value) {
                           if (is_truthy(value)) {
                               params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                           } else if (is_falsey(value)) {
                               params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                           } else if (is_autoy(value)) {
                               params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
                           } else {
                               throw std::runtime_error(
                                   string_format("error: unknown value for --flash-attn: '%s'\n", value.c_str()));
                           }
                       }).set_env("LLAMA_ARG_FLASH_ATTN"));
    add_opt(common_arg(
        {"-p", "--prompt"}, "PROMPT",
        "prompt to start generation with; for system message, use -sys",
        [](common_params & params, const std::string & value) {
            params.prompt = value;
        }
    ).set_excludes({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-sys", "--system-prompt"}, "PROMPT",
        "system prompt to use with model (if applicable, depending on chat template)",
        [](common_params & params, const std::string & value) {
            params.system_prompt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_DIFFUSION, LLAMA_EXAMPLE_MTMD}));
    add_opt(common_arg(
        {"--perf"},
        {"--no-perf"},
        string_format("whether to enable internal libllama performance timings (default: %s)", params.no_perf ? "true" : "false"),
        [](common_params & params, bool value) {
            params.no_perf = !value;
            params.sampling.no_perf = !value;
        }
    ).set_env("LLAMA_ARG_PERF"));
    add_opt(common_arg(
        {"--show-timings"},
        {"--no-show-timings"},
        string_format("whether to show timing information after each response (default: %s)", params.show_timings ? "true" : "false"),
        [](common_params & params, bool value) {
            params.show_timings = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SHOW_TIMINGS"));
    add_opt(common_arg(
        {"-f", "--file"}, "FNAME",
        "a file containing the prompt (default: none)",
        [](common_params & params, const std::string & value) {
            params.prompt = read_file(value);
            // store the external file name in params
            params.prompt_file = value;
            if (!params.prompt.empty() && params.prompt.back() == '\n') {
                params.prompt.pop_back();
            }
        }
    ).set_excludes({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-sysf", "--system-prompt-file"}, "FNAME",
        "a file containing the system prompt (default: none)",
        [](common_params & params, const std::string & value) {
            params.system_prompt = read_file(value);
            if (!params.system_prompt.empty() && params.system_prompt.back() == '\n') {
                params.system_prompt.pop_back();
            }
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_DIFFUSION}));
    add_opt(common_arg(
        {"--in-file"}, "FNAME",
        "an input file (use comma-separated values to specify multiple files)",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                std::ifstream file(item);
                if (!file) {
                    throw std::runtime_error(string_format("error: failed to open file '%s'\n", item.c_str()));
                }
                params.in_files.push_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"-bf", "--binary-file"}, "FNAME",
        "binary file containing the prompt (default: none)",
        [](common_params & params, const std::string & value) {
            std::ifstream file(value, std::ios::binary);
            if (!file) {
                throw std::runtime_error(string_format("error: failed to open file '%s'\n", value.c_str()));
            }
            // store the external file name in params
            params.prompt_file = value;
            std::ostringstream ss;
            ss << file.rdbuf();
            params.prompt = ss.str();
            fprintf(stderr, "Read %zu bytes from binary file %s\n", params.prompt.size(), value.c_str());
        }
    ).set_excludes({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-e", "--escape"},
        {"--no-escape"},
        string_format("whether to process escapes sequences (\\n, \\r, \\t, \\', \\\", \\\\) (default: %s)", params.escape ? "true" : "false"),
        [](common_params & params, bool value) {
            params.escape = value;
        }
    ));
    add_opt(common_arg(
        {"-ptc", "--print-token-count"}, "N",
        string_format("print token count every N tokens (default: %d)", params.n_print),
        [](common_params & params, int value) {
            params.n_print = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--prompt-cache"}, "FNAME",
        "file to cache prompt state for faster startup (default: none)",
        [](common_params & params, const std::string & value) {
            params.path_prompt_cache = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--prompt-cache-all"},
        "if specified, saves user input and generations to cache as well\n",
        [](common_params & params) {
            params.prompt_cache_all = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--prompt-cache-ro"},
        "if specified, uses the prompt cache but does not update it",
        [](common_params & params) {
            params.prompt_cache_ro = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-r", "--reverse-prompt"}, "PROMPT",
        "halt generation at PROMPT, return control in interactive mode\n",
        [](common_params & params, const std::string & value) {
            params.antiprompt.emplace_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-sp", "--special"},
        string_format("special tokens output enabled (default: %s)", params.special ? "true" : "false"),
        [](common_params & params) {
            params.special = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-cnv", "--conversation"},
        {"-no-cnv", "--no-conversation"},
        "whether to run in conversation mode:\n"
        "- does not print special tokens and suffix/prefix\n"
        "- interactive mode is also enabled\n"
        "(default: auto enabled if chat template is available)",
        [](common_params & params, bool value) {
            params.conversation_mode = value ? COMMON_CONVERSATION_MODE_ENABLED : COMMON_CONVERSATION_MODE_DISABLED;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-st", "--single-turn"},
        "run conversation for a single turn only, then exit when done\n"
        "will not be interactive if first turn is predefined with --prompt\n"
        "(default: false)",
        [](common_params & params) {
            params.single_turn = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-i", "--interactive"},
        string_format("run in interactive mode (default: %s)", params.interactive ? "true" : "false"),
        [](common_params & params) {
            params.interactive = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-if", "--interactive-first"},
        string_format("run in interactive mode and wait for input right away (default: %s)", params.interactive_first ? "true" : "false"),
        [](common_params & params) {
            params.interactive_first = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-mli", "--multiline-input"},
        "allows you to write or paste multiple lines without ending each in '\\'",
        [](common_params & params) {
            params.multiline_input = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--in-prefix-bos"},
        "prefix BOS to user inputs, preceding the `--in-prefix` string",
        [](common_params & params) {
            params.input_prefix_bos = true;
            params.enable_chat_template = false;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--in-prefix"}, "STRING",
        "string to prefix user inputs with (default: empty)",
        [](common_params & params, const std::string & value) {
            params.input_prefix = value;
            params.enable_chat_template = false;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--in-suffix"}, "STRING",
        "string to suffix after user inputs with (default: empty)",
        [](common_params & params, const std::string & value) {
            params.input_suffix = value;
            params.enable_chat_template = false;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"--warmup"},
        {"--no-warmup"},
        string_format("whether to perform warmup with an empty run (default: %s)", params.warmup ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.warmup = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_MTMD, LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_RETRIEVAL, LLAMA_EXAMPLE_PERPLEXITY, LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--warmup-ubatch"},
        "[prefault] warm up with a full ubatch of dummy tokens instead of one or two, so the device pool, the compute "
        "and input buffers and the backend libraries reach their prefill size before the first long prompt (default: off)",
        [](common_params & params) {
            params.warmup_ubatch = true;
        }
    ).set_env("LLAMA_ARG_WARMUP_UBATCH").set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--spm-infill"},
        string_format(
            "use Suffix/Prefix/Middle pattern for infill (instead of Prefix/Suffix/Middle) as some models prefer this. (default: %s)",
            params.spm_infill ? "enabled" : "disabled"
        ),
        [](common_params & params) {
            params.spm_infill = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--samplers"}, "SAMPLERS",
        string_format("samplers that will be used for generation in the order, separated by \';\'\n(default: %s)", sampler_type_names.c_str()),
        [](common_params & params, const std::string & value) {
            const auto sampler_names = string_split<std::string>(value, ';');
            params.sampling.samplers = common_sampler_types_from_names(sampler_names);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-s", "--seed"}, "SEED",
        string_format("RNG seed (default: %d, use random seed for %d)", params.sampling.seed, LLAMA_DEFAULT_SEED),
        [](common_params & params, const std::string & value) {
            params.sampling.seed = std::stoul(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--sampler-seq", "--sampling-seq"}, "SEQUENCE",
        string_format("simplified sequence for samplers that will be used (default: %s)", sampler_type_chars.c_str()),
        [](common_params & params, const std::string & value) {
            params.sampling.samplers = common_sampler_types_from_chars(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--ignore-eos"},
        "ignore end of stream token and continue generating (implies --logit-bias EOS-inf)",
        [](common_params & params) {
            params.sampling.ignore_eos = true;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--temp", "--temperature"}, "N",
        string_format("temperature (default: %.2f)", (double)params.sampling.temp),
        [](common_params & params, const std::string & value) {
            params.sampling.temp = std::stof(value);
            params.sampling.temp = std::max(params.sampling.temp, 0.0f);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP;
        }
    ).set_sampling().set_env("LLAMA_ARG_TEMPERATURE"));
    add_opt(common_arg(
        {"--top-k"}, "N",
        string_format("top-k sampling (default: %d, 0 = disabled)", params.sampling.top_k),
        [](common_params & params, int value) {
            params.sampling.top_k = value;
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K;
        }
    ).set_sampling().set_env("LLAMA_ARG_TOP_K"));
    add_opt(common_arg(
        {"--top-p"}, "N",
        string_format("top-p sampling (default: %.2f, 1.0 = disabled)", (double)params.sampling.top_p),
        [](common_params & params, const std::string & value) {
            params.sampling.top_p = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P;
        }
    ).set_sampling().set_env("LLAMA_ARG_TOP_P"));
    add_opt(common_arg(
        {"--min-p"}, "N",
        string_format("min-p sampling (default: %.2f, 0.0 = disabled)", (double)params.sampling.min_p),
        [](common_params & params, const std::string & value) {
            params.sampling.min_p = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P;
        }
    ).set_sampling().set_env("LLAMA_ARG_MIN_P"));
    add_opt(common_arg(
        {"--top-nsigma", "--top-n-sigma"}, "N",
        string_format("top-n-sigma sampling (default: %.2f, -1.0 = disabled)", params.sampling.top_n_sigma),
        [](common_params & params, const std::string & value) {
            params.sampling.top_n_sigma = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--xtc-probability"}, "N",
        string_format("xtc probability (default: %.2f, 0.0 = disabled)", (double)params.sampling.xtc_probability),
        [](common_params & params, const std::string & value) {
            params.sampling.xtc_probability = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--xtc-threshold"}, "N",
        string_format("xtc threshold (default: %.2f, 1.0 = disabled)", (double)params.sampling.xtc_threshold),
        [](common_params & params, const std::string & value) {
            params.sampling.xtc_threshold = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--typical", "--typical-p"}, "N",
        string_format("locally typical sampling, parameter p (default: %.2f, 1.0 = disabled)", (double)params.sampling.typ_p),
        [](common_params & params, const std::string & value) {
            params.sampling.typ_p = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--repeat-last-n"}, "N",
        string_format("last n tokens to consider for penalize (default: %d, 0 = disabled)", params.sampling.penalty_last_n),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::runtime_error(string_format("error: invalid repeat-last-n = %d\n", value));
            }
            params.sampling.penalty_last_n = value;
            params.sampling.n_prev = std::max(params.sampling.n_prev, params.sampling.penalty_last_n);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--repeat-penalty"}, "N",
        string_format("penalize repeat sequence of tokens (default: %.2f, 1.0 = disabled)", (double)params.sampling.penalty_repeat),
        [](common_params & params, const std::string & value) {
            const float penalty_repeat = std::stof(value);
            if (!std::isfinite(penalty_repeat) ||
                penalty_repeat <= 0.0f ||
                !std::isfinite(1.0f/penalty_repeat)) {
                throw std::runtime_error("error: repeat-penalty must be finite and greater than 0\n");
            }
            params.sampling.penalty_repeat = penalty_repeat;
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT;
        }
    ).set_sampling().set_env("LLAMA_ARG_REPEAT_PENALTY"));
    add_opt(common_arg(
        {"--presence-penalty"}, "N",
        string_format("repeat alpha presence penalty (default: %.2f, 0.0 = disabled)", (double)params.sampling.penalty_present),
        [](common_params & params, const std::string & value) {
            const float penalty_present = std::stof(value);
            if (!std::isfinite(penalty_present)) {
                throw std::runtime_error("error: presence-penalty must be finite\n");
            }
            params.sampling.penalty_present = penalty_present;
        }
    ).set_sampling().set_env("LLAMA_ARG_PRESENCE_PENALTY"));
    add_opt(common_arg(
        {"--frequency-penalty"}, "N",
        string_format("repeat alpha frequency penalty (default: %.2f, 0.0 = disabled)", (double)params.sampling.penalty_freq),
        [](common_params & params, const std::string & value) {
            const float penalty_freq = std::stof(value);
            if (!std::isfinite(penalty_freq)) {
                throw std::runtime_error("error: frequency-penalty must be finite\n");
            }
            params.sampling.penalty_freq = penalty_freq;
        }
    ).set_sampling().set_env("LLAMA_ARG_FREQUENCY_PENALTY"));
    add_opt(common_arg(
        {"--dry-multiplier"}, "N",
        string_format("set DRY sampling multiplier (default: %.2f, 0.0 = disabled)", (double)params.sampling.dry_multiplier),
        [](common_params & params, const std::string & value) {
            params.sampling.dry_multiplier = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-base"}, "N",
        string_format("set DRY sampling base value (default: %.2f)", (double)params.sampling.dry_base),
        [](common_params & params, const std::string & value) {
            float potential_base = std::stof(value);
            if (potential_base >= 1.0f)
            {
                params.sampling.dry_base = potential_base;
            }
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-allowed-length"}, "N",
        string_format("set allowed length for DRY sampling (default: %d)", params.sampling.dry_allowed_length),
        [](common_params & params, int value) {
            params.sampling.dry_allowed_length = value;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-penalty-last-n"}, "N",
        string_format("set DRY penalty for the last n tokens (default: %d, 0 = disable)", params.sampling.dry_penalty_last_n),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::runtime_error(string_format("error: invalid dry-penalty-last-n = %d\n", value));
            }
            params.sampling.dry_penalty_last_n = value;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dry-sequence-breaker"}, "STRING",
        string_format("add sequence breaker for DRY sampling, clearing out default breakers (%s) in the process; use \"none\" to not use any sequence breakers\n",
            params.sampling.dry_sequence_breakers.empty() ? "none" :
            std::accumulate(std::next(params.sampling.dry_sequence_breakers.begin()),
                params.sampling.dry_sequence_breakers.end(),
                std::string("'") + (params.sampling.dry_sequence_breakers[0] == "\n" ? "\\n" : params.sampling.dry_sequence_breakers[0]) + "'",
                [](const std::string& a, const std::string& b) {
                    std::string formatted_b = (b == "\n") ? "\\n" : b;
                    return a + ", '" + formatted_b + "'";
                }).c_str()),
        [](common_params & params, const std::string & value) {
            static bool defaults_cleared = false;

            if (!defaults_cleared) {
                params.sampling.dry_sequence_breakers.clear();
                defaults_cleared = true;
            }

            if (value == "none") {
                params.sampling.dry_sequence_breakers.clear();
            } else {
                params.sampling.dry_sequence_breakers.emplace_back(value);
            }
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--adaptive-target"}, "N",
        string_format("adaptive-p: select tokens near this probability (valid range 0.0 "
                      "to 1.0; negative = disabled) (default: %.2f)\n"
                      "[(more info)](https://github.com/ggml-org/llama.cpp/pull/17927)",
                      (double)params.sampling.adaptive_target),
        [](common_params & params, const std::string & value) {
            params.sampling.adaptive_target = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--adaptive-decay"}, "N",
        string_format("adaptive-p: decay rate for target adaptation over time. lower values "
                      "are more reactive, higher values are more stable.\n"
                      "(valid range 0.0 to 0.99) (default: %.2f)",
                      (double)params.sampling.adaptive_decay),
        [](common_params & params, const std::string & value) {
            params.sampling.adaptive_decay = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dynatemp-range"}, "N",
        string_format("dynamic temperature range (default: %.2f, 0.0 = disabled)", (double)params.sampling.dynatemp_range),
        [](common_params & params, const std::string & value) {
            params.sampling.dynatemp_range = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--dynatemp-exp"}, "N",
        string_format("dynamic temperature exponent (default: %.2f)", (double)params.sampling.dynatemp_exponent),
        [](common_params & params, const std::string & value) {
            params.sampling.dynatemp_exponent = std::stof(value);
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--mirostat"}, "N",
        string_format("use Mirostat sampling.\nTop K, Nucleus and Locally Typical samplers are ignored if used.\n"
        "(default: %d, 0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0)", params.sampling.mirostat),
        [](common_params & params, int value) {
            params.sampling.mirostat = value;
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--mirostat-lr"}, "N",
        string_format("Mirostat learning rate, parameter eta (default: %.2f)", (double)params.sampling.mirostat_eta),
        [](common_params & params, const std::string & value) {
            params.sampling.mirostat_eta = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--mirostat-ent"}, "N",
        string_format("Mirostat target entropy, parameter tau (default: %.2f)", (double)params.sampling.mirostat_tau),
        [](common_params & params, const std::string & value) {
            params.sampling.mirostat_tau = std::stof(value);
            params.sampling.user_sampling_config |= common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-l", "--logit-bias"}, "TOKEN_ID(+/-)BIAS",
        "modifies the likelihood of token appearing in the completion,\n"
        "i.e. `--logit-bias 15043+1` to increase likelihood of token ' Hello',\n"
        "or `--logit-bias 15043-1` to decrease likelihood of token ' Hello'",
        [](common_params & params, const std::string & value) {
            std::stringstream ss(value);
            llama_token key;
            char sign;
            std::string value_str;
            try {
                if (ss >> key && ss >> sign && std::getline(ss, value_str) && (sign == '+' || sign == '-')) {
                    const float bias = std::stof(value_str) * ((sign == '-') ? -1.0f : 1.0f);
                    params.sampling.logit_bias.push_back({key, bias});
                } else {
                    throw std::invalid_argument("invalid input format");
                }
            } catch (const std::exception&) {
                throw std::invalid_argument("invalid input format");
            }
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--grammar"}, "GRAMMAR",
        "BNF-like grammar to constrain generations (see samples in grammars/ dir)",
        [](common_params & params, const std::string & value) {
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_USER, value};
            params.sampling.json_schema.clear();
        }
    ).set_sampling());
    add_opt(common_arg(
        {"--grammar-file"}, "FNAME",
        "file to read grammar from",
        [](common_params & params, const std::string & value) {
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_USER, read_file(value)};
            params.sampling.json_schema.clear();
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-j", "--json-schema"}, "SCHEMA",
        "JSON schema to constrain generations (https://json-schema.org/), e.g. `{\"type\": \"object\"}` for any JSON object",
        [](common_params & params, const std::string & value) {
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, json_schema_to_grammar(json::parse(value))};
            params.sampling.json_schema = value;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-jf", "--json-schema-file"}, "FILE",
        "File containing a JSON schema to constrain generations (https://json-schema.org/), e.g. `{\"type\": \"object\"}` for any JSON object",
        [](common_params & params, const std::string & value) {
            std::ifstream file(value);
            if (!file) {
                throw std::runtime_error(string_format("error: failed to open file '%s'\n", value.c_str()));
            }
            std::string schema;
            std::copy(
                std::istreambuf_iterator<char>(file),
                std::istreambuf_iterator<char>(),
                std::back_inserter(schema)
            );
            params.sampling.grammar = {COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, json_schema_to_grammar(json::parse(schema))};
            params.sampling.json_schema = schema;
        }
    ).set_sampling());
    add_opt(common_arg(
        {"-bs", "--backend-sampling"},
        "enable backend sampling (experimental) (default: disabled)",
        [](common_params & params) {
            params.sampling.backend_sampling = true;
        }
    ).set_sampling().set_env("LLAMA_ARG_BACKEND_SAMPLING"));
    add_opt(common_arg(
        {"--pooling"}, "{none,mean,cls,last,rank}",
        "pooling type for embeddings, use model default if unspecified",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "none") { params.pooling_type = LLAMA_POOLING_TYPE_NONE; }
            else if (value == "mean") { params.pooling_type = LLAMA_POOLING_TYPE_MEAN; }
            else if (value == "cls")  { params.pooling_type = LLAMA_POOLING_TYPE_CLS;  }
            else if (value == "last") { params.pooling_type = LLAMA_POOLING_TYPE_LAST; }
            else if (value == "rank") { params.pooling_type = LLAMA_POOLING_TYPE_RANK; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_RETRIEVAL, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_DEBUG}).set_env("LLAMA_ARG_POOLING"));
    add_opt(common_arg(
        {"--attention"}, "{causal,non-causal}",
        "attention type for embeddings, use model default if unspecified",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "causal") { params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL; }
            else if (value == "non-causal") { params.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--rope-scaling"}, "{none,linear,yarn}",
        "RoPE frequency scaling method, defaults to linear unless specified by the model",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "none") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE; }
            else if (value == "linear") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR; }
            else if (value == "yarn") { params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_env("LLAMA_ARG_ROPE_SCALING_TYPE"));
    add_opt(common_arg(
        {"--rope-scale"}, "N",
        "RoPE context scaling factor, expands context by a factor of N",
        [](common_params & params, const std::string & value) {
            params.rope_freq_scale = 1.0f / std::stof(value);
        }
    ).set_env("LLAMA_ARG_ROPE_SCALE"));
    add_opt(common_arg(
        {"--rope-freq-base"}, "N",
        "RoPE base frequency, used by NTK-aware scaling (default: loaded from model)",
        [](common_params & params, const std::string & value) {
            params.rope_freq_base = std::stof(value);
        }
    ).set_env("LLAMA_ARG_ROPE_FREQ_BASE"));
    add_opt(common_arg(
        {"--rope-freq-scale"}, "N",
        "RoPE frequency scaling factor, expands context by a factor of 1/N",
        [](common_params & params, const std::string & value) {
            params.rope_freq_scale = std::stof(value);
        }
    ).set_env("LLAMA_ARG_ROPE_FREQ_SCALE"));
    add_opt(common_arg(
        {"--yarn-orig-ctx"}, "N",
        string_format("YaRN: original context size of model (default: %d = model training context size)", params.yarn_orig_ctx),
        [](common_params & params, int value) {
            params.yarn_orig_ctx = value;
        }
    ).set_env("LLAMA_ARG_YARN_ORIG_CTX"));
    add_opt(common_arg(
        {"--yarn-ext-factor"}, "N",
        string_format("YaRN: extrapolation mix factor (default: %.2f, 0.0 = full interpolation)", (double)params.yarn_ext_factor),
        [](common_params & params, const std::string & value) {
            params.yarn_ext_factor = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_EXT_FACTOR"));
    add_opt(common_arg(
        {"--yarn-attn-factor"}, "N",
        string_format("YaRN: scale sqrt(t) or attention magnitude (default: %.2f)", (double)params.yarn_attn_factor),
        [](common_params & params, const std::string & value) {
            params.yarn_attn_factor = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_ATTN_FACTOR"));
    add_opt(common_arg(
        {"--yarn-beta-slow"}, "N",
        string_format("YaRN: high correction dim or alpha (default: %.2f)", (double)params.yarn_beta_slow),
        [](common_params & params, const std::string & value) {
            params.yarn_beta_slow = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_BETA_SLOW"));
    add_opt(common_arg(
        {"--yarn-beta-fast"}, "N",
        string_format("YaRN: low correction dim or beta (default: %.2f)", (double)params.yarn_beta_fast),
        [](common_params & params, const std::string & value) {
            params.yarn_beta_fast = std::stof(value);
        }
    ).set_env("LLAMA_ARG_YARN_BETA_FAST"));
    add_opt(common_arg(
        {"-gan", "--grp-attn-n"}, "N",
        string_format("group-attention factor (default: %d)", params.grp_attn_n),
        [](common_params & params, int value) {
            params.grp_attn_n = value;
        }
    ).set_env("LLAMA_ARG_GRP_ATTN_N").set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_PASSKEY}));
    add_opt(common_arg(
        {"-gaw", "--grp-attn-w"}, "N",
        string_format("group-attention width (default: %d)", params.grp_attn_w),
        [](common_params & params, int value) {
            params.grp_attn_w = value;
        }
    ).set_env("LLAMA_ARG_GRP_ATTN_W").set_examples({LLAMA_EXAMPLE_COMPLETION}));
    add_opt(common_arg(
        {"-kvo", "--kv-offload"},
        {"-nkvo", "--no-kv-offload"},
        string_format("whether to enable KV cache offloading (default: %s)", params.no_kv_offload ? "disabled" : "enabled"),
        [](common_params & params, bool value) {
            params.no_kv_offload = !value;
        }
    ).set_env("LLAMA_ARG_KV_OFFLOAD"));
    add_opt(common_arg(
        {"--repack"},
        {"-nr", "--no-repack"},
        string_format("whether to enable weight repacking (default: %s)", params.no_extra_bufts ? "disabled" : "enabled"),
        [](common_params & params, bool value) {
            params.no_extra_bufts = !value;
        }
    ).set_env("LLAMA_ARG_REPACK"));
    add_opt(common_arg(
        {"--no-host"},
        "bypass host buffer allowing extra buffers to be used",
        [](common_params & params) {
            params.no_host = true;
        }
    ).set_env("LLAMA_ARG_NO_HOST"));
    add_opt(common_arg(
        {"-ctk", "--cache-type-k"}, "TYPE",
        string_format(
            "KV cache data type for K\n"
            "allowed values: %s\n"
            "(default: %s)",
            get_all_kv_cache_types().c_str(),
            ggml_type_name(params.cache_type_k)
        ),
        [](common_params & params, const std::string & value) {
            params.cache_type_k = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_CACHE_TYPE_K"));
    add_opt(common_arg(
        {"-ctv", "--cache-type-v"}, "TYPE",
        string_format(
            "KV cache data type for V\n"
            "allowed values: %s\n"
            "(default: %s)",
            get_all_kv_cache_types().c_str(),
            ggml_type_name(params.cache_type_v)
        ),
        [](common_params & params, const std::string & value) {
            params.cache_type_v = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_CACHE_TYPE_V"));
    add_opt(common_arg(
        {"--hellaswag"},
        "compute HellaSwag score over random tasks from datafile supplied with -f",
        [](common_params & params) {
            params.hellaswag = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--hellaswag-tasks"}, "N",
        string_format("number of tasks to use when computing the HellaSwag score (default: %zu)", params.hellaswag_tasks),
        [](common_params & params, int value) {
            params.hellaswag_tasks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--winogrande"},
        "compute Winogrande score over random tasks from datafile supplied with -f",
        [](common_params & params) {
            params.winogrande = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--winogrande-tasks"}, "N",
        string_format("number of tasks to use when computing the Winogrande score (default: %zu)", params.winogrande_tasks),
        [](common_params & params, int value) {
            params.winogrande_tasks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--multiple-choice"},
        "compute multiple choice score over random tasks from datafile supplied with -f",
        [](common_params & params) {
            params.multiple_choice = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--multiple-choice-tasks"}, "N",
        string_format("number of tasks to use when computing the multiple choice score (default: %zu)", params.multiple_choice_tasks),
        [](common_params & params, int value) {
            params.multiple_choice_tasks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--kl-divergence"},
        "computes KL-divergence to logits provided via --kl-divergence-base",
        [](common_params & params) {
            params.kl_divergence = true;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--save-all-logits", "--kl-divergence-base"}, "FNAME",
        "set logits file",
        [](common_params & params, const std::string & value) {
            params.logits_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--ppl-stride"}, "N",
        string_format("stride for perplexity calculation (default: %d)", params.ppl_stride),
        [](common_params & params, int value) {
            params.ppl_stride = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    add_opt(common_arg(
        {"--ppl-output-type"}, "<0|1>",
        string_format("output type for perplexity calculation (default: %d)", params.ppl_output_type),
        [](common_params & params, int value) {
            params.ppl_output_type = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PERPLEXITY}));
    if (ex == LLAMA_EXAMPLE_SERVER) {
        // this is to make sure this option appears in the server-specific section of the help message
        add_opt(common_arg(
            {"-np", "--parallel"}, "N",
            string_format("number of server slots (default: %d, -1 = auto)", params.n_parallel),
            [](common_params & params, int value) {
                if (value == 0) {
                    throw std::invalid_argument("error: invalid value for n_parallel\n");
                }
                params.n_parallel = value;
            }
        ).set_env("LLAMA_ARG_N_PARALLEL").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--seq-max"}, "N",
            string_format(
                "number of sequence ids the context starts with, and the most it may grow to; must be >= --parallel (default: %d, 0 = start at --parallel, grow up to the library maximum)\n"
                "sequences outlive their slot: with --kv-unified the server raises the ceiling by one whenever a new conversation needs an id and the loaded model says one more fits, and lowers it again when idle\n"
                "NOT FREE: every id below the ceiling is charged its full recurrent state, whether used or not\n"
                "(hybrid/recurrent models; GLM-5.3-Flash: ~437 MiB per id with MTP rollback rows, ~146 MiB without)\n"
                "and without --kv-unified the KV cache is split into N streams, so per-slot context shrinks to n_ctx/N and the ceiling cannot move",
                params.n_seq_max),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --seq-max\n");
                }
                params.n_seq_max = value;
            }
        ).set_env("LLAMA_ARG_SEQ_MAX").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--seq-max-headroom"}, "MiB",
            string_format(
                "device memory to leave free when raising the sequence ceiling at runtime (default: %d)\n"
                "the raise is refused when a device would have less than this left after paying for one more sequence",
                params.seq_max_headroom_mib),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --seq-max-headroom\n");
                }
                params.seq_max_headroom_mib = value;
            }
        ).set_env("LLAMA_ARG_SEQ_MAX_HEADROOM").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-min-ctx"}, "N",
            string_format(
                "[pool] KV cells one conversation can always have (default: %d, 0 = derive: n_batch)\n"
                "the one constant of the elastic pool: one sequence's fixed cost plus this many cells is held back on every device,\n"
                "so a conversation can always make progress; the pool never shrinks below what is held plus this",
                params.pool_min_ctx),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --pool-min-ctx\n");
                }
                params.pool_min_ctx = value;
            }
        ).set_env("LLAMA_ARG_POOL_MIN_CTX").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-min-grow"}, "N",
            string_format(
                "[pool] the fewest cells a grow may add while another sequence holds cells (default: %d)\n"
                "0 derives it: one batch, and never less than a 64th of the pool. A grow re-stages every live cell\n"
                "(3.2 s for 460k on the production box), so at the wall the cells that still fit are not worth it\n"
                "and the ladder moves a sequence instead. 1 lifts the floor: every grow is allowed", params.pool_min_grow),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --pool-min-grow\n");
                }
                params.pool_min_grow = value;
            }
        ).set_env("LLAMA_ARG_POOL_MIN_GROW").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-free-idle-first"},
            {"--no-pool-free-idle-first"},
            string_format(
                "[pool] at the device's wall, free a finished conversation's cells before growing the pool by the "
                "exact need (default: %s)\n"
                "a crumb grow re-stages every live cell - seconds at the pool sizes production runs - and while a "
                "crumb still fits the ladder never reaches the rung that would have moved the conversation instead",
                params.pool_free_idle_first ? "enabled" : "disabled"),
            [](common_params & params, bool value) {
                params.pool_free_idle_first = value;
            }
        ).set_env("LLAMA_ARG_POOL_FREE_IDLE_FIRST").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-admit"}, "POLICY",
            string_format(
                "[pool-admit] who pays when another job needs a running generation's KV cells. 'wait' (default) makes\n"
                "that job wait for the runner to finish; 'quantum' suspends the runner with a copy and owes it the turn\n"
                "--pool-turn-tokens asks for. (default: %s)", params.pool_admit_policy == 0 ? "wait" : "quantum"
            ),
            [](common_params & params, const std::string & value) {
                if (value == "wait") {
                    params.pool_admit_policy = 0;
                } else if (value == "quantum") {
                    params.pool_admit_policy = 1;
                } else {
                    throw std::invalid_argument("error: --pool-admit must be 'wait' or 'quantum'\n");
                }
            }
        ).set_env("LLAMA_ARG_POOL_ADMIT").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-turn-tokens"}, "N",
            string_format(
                "[pool-admit] a generation resumed from a copy may run this many tokens before the pool may take it again,\n"
                "so the copy it cost is paid for before it is taken twice. Negative derives it from the conversation's\n"
                "own size (~cells/40, never below --slot-quantum). (default: %d, 0 = off)", params.pool_turn_tokens
            ),
            [](common_params & params, int value) {
                params.pool_turn_tokens = value;
            }
        ).set_env("LLAMA_ARG_POOL_TURN_TOKENS").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-grow-refuse-ms"}, "N",
            string_format(
                "[pool] remember a refused grow for this long instead of pricing it again on every tick; a pool at the\n"
                "device wall is asked thousands of times a minute without it. (default: %d, 0 = ask every time)",
                params.pool_grow_refuse_ms
            ),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --pool-grow-refuse-ms\n");
                }
                params.pool_grow_refuse_ms = value;
            }
        ).set_env("LLAMA_ARG_POOL_GROW_REFUSE_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-restore-evict"},
            "[pool-restore-evict] a state restore the launch ladder refuses keeps driving the batch path's\n"
            "own room-making routine (evict, offload, park, suspend - the rungs the prompt's prefill chunks\n"
            "ride) until the record fits or nothing can move: a restore never loses to the prefill of the\n"
            "same request. The bounded wait applies after it, as the last rung. (default: disabled)",
            [](common_params & params) {
                params.pool_restore_evict = true;
            }
        ).set_env("LLAMA_ARG_POOL_RESTORE_EVICT").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-restore-wait-ms"}, "N",
            string_format(
                "[pool-restore-wait] a state restore the pool refuses for cells defers its launch and waits, seat\n"
                "free, instead of prefilling the whole prompt from 0; it is admitted once the record, the new tail\n"
                "and a decode margin fit. This caps the wait; past it the prefill runs and says so.\n"
                "(default: %d, 0 = prefill at once)", params.pool_restore_wait_ms
            ),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --pool-restore-wait-ms\n");
                }
                params.pool_restore_wait_ms = value;
            }
        ).set_env("LLAMA_ARG_POOL_RESTORE_WAIT_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-suspend-host-max-mib"}, "N",
            string_format(
                "[pool-suspend] a ceiling in MiB on the host bytes the suspended generations hold: the whole KV state\n"
                "copied out when the pool takes a running generation's cells (the `sequence copies` figure of [mem]).\n"
                "Neither --cache-ram nor --host-ram-budget-mib counts these - a copy is a vector, not a state buffer -\n"
                "and production holds 30-44 GiB of them. Over it the oldest copy is written down to a record of its own\n"
                "and given back, which costs a read at its resume. If nothing can be written down (no disk tier, or the\n"
                "write fails) the copy is taken over the ceiling with a warning: nothing waits and nothing is refused.\n"
                "Set it above one full-depth state. The write-down is synchronous: one record's write on the pool's path.\n"
                "(default: %d, 0 = off, which is no ceiling at all)", params.pool_suspend_host_max_mib
            ),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --pool-suspend-host-max-mib\n");
                }
                params.pool_suspend_host_max_mib = value;
            }
        ).set_env("LLAMA_ARG_POOL_SUSPEND_HOST_MAX_MIB").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-suspend-abandon-s"}, "N",
            string_format(
                "[pool-suspend] seconds a suspended generation's host copy may wait for its resume. Past it the copy is\n"
                "written down to the disk tier, or, with nowhere to write it, the task is answered with an error and\n"
                "the copy freed: a client that left without closing its connection never sends a cancel.\n"
                "(default: %d, 0 = never)", params.pool_suspend_abandon_s
            ),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --pool-suspend-abandon-s\n");
                }
                params.pool_suspend_abandon_s = value;
            }
        ).set_env("LLAMA_ARG_POOL_SUSPEND_ABANDON_S").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--pool-static"},
            "[pool] pin the KV cell count to -c for the life of the server (default: the pool grows for tokens and shrinks for sequence ids under --kv-unified)",
            [](common_params & params) {
                params.pool_static = true;
            }
        ).set_env("LLAMA_ARG_POOL_STATIC").set_examples({LLAMA_EXAMPLE_SERVER}));
        add_opt(common_arg(
            {"--parallel-max"}, "N",
            string_format(
                "the most server slots there may be (default: %d, 0 = derive: as many as the pool holds sequences, up to the sequence ceiling's cap)\n"
                "slots follow residency: --parallel is the floor that always exists, and a slot is added for every resident sequence with work while the model says one more fits;\n"
                "set this only to hold the batch narrower than the pool - a yielded generation then stays resident and waits for a slot instead of being copied out",
                params.n_parallel_max),
            [](common_params & params, int value) {
                if (value < 0) {
                    throw std::invalid_argument("error: invalid value for --parallel-max\n");
                }
                params.n_parallel_max = value;
            }
        ).set_env("LLAMA_ARG_N_PARALLEL_MAX").set_examples({LLAMA_EXAMPLE_SERVER}));
    } else {
        add_opt(common_arg(
            {"-np", "--parallel"}, "N",
            string_format("number of parallel sequences to decode (default: %d)", params.n_parallel),
            [](common_params & params, int value) {
                params.n_parallel = value;
            }
        ).set_env("LLAMA_ARG_N_PARALLEL"));
    }
    add_opt(common_arg(
        {"-ns", "--sequences"}, "N",
        string_format("number of sequences to decode (default: %d)", params.n_sequences),
        [](common_params & params, int value) {
            params.n_sequences = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"-cb", "--cont-batching"},
        {"-nocb", "--no-cont-batching"},
        string_format("whether to enable continuous batching (a.k.a dynamic batching) (default: %s)", params.cont_batching ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cont_batching = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CONT_BATCHING"));
    add_opt(common_arg(
        {"-mm", "--mmproj"}, "FILE",
        "path to a multimodal projector file. see tools/mtmd/README.md\n"
        "note: if -hf is used, this argument can be omitted",
        [](common_params & params, const std::string & value) {
            params.mmproj.path = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ"));
    add_opt(common_arg(
        {"-mmu", "--mmproj-url"}, "URL",
        "URL to a multimodal projector file. see tools/mtmd/README.md",
        [](common_params & params, const std::string & value) {
            params.mmproj.url = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ_URL"));
    add_opt(common_arg(
        {"--mmproj-auto"},
        {"--no-mmproj", "--no-mmproj-auto"},
        string_format("whether to use multimodal projector file (if available), useful when using -hf (default: %s)", params.no_mmproj ? "disabled" : "enabled"),
        [](common_params & params, bool value) {
            params.no_mmproj = !value;
        }
    ).set_examples({LLAMA_EXAMPLE_MTMD, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_DOWNLOAD}).set_env("LLAMA_ARG_MMPROJ_AUTO"));
    add_opt(common_arg(
        {"--mmproj-offload"},
        {"--no-mmproj-offload"},
        string_format("whether to enable GPU offloading for multimodal projector (default: %s)", params.mmproj_use_gpu ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.mmproj_use_gpu = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_MMPROJ_OFFLOAD"));
    add_opt(common_arg(
        // note: "-mmdev" must sort after "--rpc" in the preset map, else RPC devices are not registered yet
        {"-mmdev", "--mmproj-device"}, "DEVICE",
        "device to use for multimodal projector (none = don't offload, default: follows --device)\n"
        "use --list-devices to see a list of available devices",
        [](common_params & params, const std::string & value) {
            if (value == "none") {
                params.mmproj_use_gpu = false;
                params.mmproj_device  = nullptr;
                return;
            }
            auto devices = parse_device_list(value);
            // parse_device_list pushes nullptr at back so devices is length 2 for single device.
            if (devices.size() > 2) {
                throw std::invalid_argument("only one device may be specified for mmproj");
            }
            params.mmproj_use_gpu = true;
            params.mmproj_device  = devices.front();
        }
    ).set_examples(mmproj_examples).set_env("MTMD_BACKEND_DEVICE")); // no LLAMA_ARG_ prefix for backward compatibility reason
    add_opt(common_arg(
        {"--image", "--audio", "--video"}, "FILE",
        "path to an image, audio, or video file. use with multimodal models, use comma-separated values for multiple files\n",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.image.emplace_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_MTMD, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--image-min-tokens"}, "N",
        "minimum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model)",
        [](common_params & params, int value) {
            params.image_min_tokens = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_IMAGE_MIN_TOKENS"));
    add_opt(common_arg(
        {"--image-max-tokens"}, "N",
        "maximum number of tokens each image can take, only used by vision models with dynamic resolution (default: read from model)",
        [](common_params & params, int value) {
            params.image_max_tokens = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_IMAGE_MAX_TOKENS"));
    add_opt(common_arg(
        {"--mtmd-batch-max-tokens"}, "N",
        string_format("maximum number of image tokens per batch when encoding images (default: %d)", params.mtmd_batch_max_tokens),
        [](common_params & params, int value) {
            params.mtmd_batch_max_tokens = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MTMD_BATCH_MAX_TOKENS"));
    add_opt(common_arg(
        {"--video-fps"}, "N",
        string_format("target video frame rate (default: %.1f)", params.video_fps),
        [](common_params & params, const std::string & value) {
            params.video_fps = std::stof(value);
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_VIDEO_FPS"));
    add_opt(common_arg(
        {"--video-timestamp-interval"}, "N",
        string_format("interval in milliseconds between text timestamps (default: %" PRId64 ")", params.video_timestamp_interval_ms),
        [](common_params & params, int value) {
            params.video_timestamp_interval_ms = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_VIDEO_TIMESTAMP_INTERVAL"));
    add_opt(common_arg(
        {"--video-ffmpeg-dir"}, "DIR",
        "path to the directory containing ffmpeg and ffprobe (default: search in PATH)",
        [](common_params & params, const std::string & value) {
            params.video_ffmpeg_bin_dir = value;
        }
    ).set_examples(mmproj_examples).set_env("LLAMA_ARG_VIDEO_FFMPEG_DIR"));
    add_opt(common_arg(
        {"--rpc"}, "SERVERS",
        "comma-separated list of RPC servers (host:port)",
        [](common_params & params, const std::string & value) {
            if (!llama_supports_rpc()) {
                throw std::invalid_argument("RPC not supported in this build");
            }
            add_rpc_devices(value);
            GGML_UNUSED(params);
        }
    ).set_env("LLAMA_ARG_RPC"));
    add_opt(common_arg(
        {"-lm", "--load-mode"}, "MODE",
        "model loading mode (default: auto)\n"
        "- auto: mmap, unless a device does not support it\n"
        "- none: no special loading mode\n"
        "- mmap: memory-map model (if mmap disabled, slower load but may reduce pageouts if not using mlock)\n"
        "- mlock: force system to keep model in RAM rather than swapping or compressing\n"
        "- mmap+mlock: mmap + force system to keep model in RAM rather than swapping or compressing\n"
        "- dio: use DirectIO if available\n",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "auto")       { params.load_mode = LLAMA_LOAD_MODE_AUTO;       }
            else if (value == "none")       { params.load_mode = LLAMA_LOAD_MODE_NONE;       }
            else if (value == "mmap")       { params.load_mode = LLAMA_LOAD_MODE_MMAP;       }
            else if (value == "mlock")      { params.load_mode = LLAMA_LOAD_MODE_MLOCK;      }
            else if (value == "mmap+mlock") { params.load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK; }
            else if (value == "dio")        { params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;  }
            else { throw std::invalid_argument("invalid value"); }
            params.moe_cache_fit_keep.load_mode = true;
        }
    ).set_env("LLAMA_ARG_LOAD_MODE"));
    add_opt(common_arg(
        {"-lzm", "--lazy-mode"}, "MODE",
        "on-demand reading of certain tensors, for example per-layer embeddings (default: auto)\n"
        "- on: read the rows of such tensors from disk on demand instead of keeping them resident (requires mmap)\n"
        "- auto: on, but only for tensors larger than 4 GiB\n"
        "- off: always keep them resident",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "on")   { params.lazy_mode = LLAMA_LAZY_MODE_ON;   }
            else if (value == "auto") { params.lazy_mode = LLAMA_LAZY_MODE_AUTO; }
            else if (value == "off")  { params.lazy_mode = LLAMA_LAZY_MODE_OFF;  }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_env("LLAMA_ARG_LAZY_MODE"));
    add_opt(common_arg(
        {"--numa"}, "TYPE",
        "attempt optimizations that help on some NUMA systems\n"
        "- distribute: spread execution evenly over all nodes\n"
        "- isolate: only spawn threads on CPUs on the node that execution started on\n"
        "- numactl: use the CPU map provided by numactl\n"
        "if run without this previously, it is recommended to drop the system page cache before using this\n"
        "see https://github.com/ggml-org/llama.cpp/issues/1437",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "distribute" || value == "") { params.numa = GGML_NUMA_STRATEGY_DISTRIBUTE; }
            else if (value == "isolate") { params.numa = GGML_NUMA_STRATEGY_ISOLATE; }
            else if (value == "numactl") { params.numa = GGML_NUMA_STRATEGY_NUMACTL; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_env("LLAMA_ARG_NUMA"));
    add_opt(common_arg(
        {"-dev", "--device"}, "<dev1,dev2,..>",
        "comma-separated list of devices to use for offloading (none = don't offload)\n"
        "use --list-devices to see a list of available devices",
        [](common_params & params, const std::string & value) {
            params.devices = parse_device_list(value);
        }
    ).set_env("LLAMA_ARG_DEVICE"));
    add_opt(common_arg(
        {"--tp-devices"}, "<dev1,dev2,..>[;<dev3,dev4,..>]",
        "devices that form one tensor-parallel group TP0 (repeat the flag or separate groups by ';' for TP1, ..)\n"
        "layers are split by -ts over [TP0, TP1, .., remaining devices], -ot can place tensors on TP<n>\n"
        "use with -sm layer and --fit off (default: none)",
        [](common_params & params, const std::string & value) {
            for (const auto & group : string_split<std::string>(value, ';')) {
                auto devs = parse_device_list(group);
                if (devs.empty() || devs.front() == nullptr) {
                    throw std::invalid_argument("a tensor-parallel group needs at least one device");
                }
                devs.pop_back();
                params.tp_groups.push_back(devs);
            }
        }
    ).set_env("LLAMA_ARG_TP_DEVICES"));
    add_opt(common_arg(
        {"--list-devices"},
        "print list of available devices and exit",
        [](common_params &) {
            common_print_available_devices();
            exit(0);
        }
    ));
    add_opt(common_arg(
        {"-ot", "--override-tensor"}, "<tensor name pattern>=<buffer type>,...",
        "override tensor buffer type", [](common_params & params, const std::string & value) {
            parse_tensor_buffer_overrides(value, params.tensor_buft_overrides);
        }
    ).set_env("LLAMA_ARG_OVERRIDE_TENSOR"));
    add_opt(common_arg(
        {"-cmoe", "--cpu-moe"},
        "keep all Mixture of Experts (MoE) weights in the CPU",
        [](common_params & params) {
            params.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
        }
    ).set_env("LLAMA_ARG_CPU_MOE"));
    add_opt(common_arg(
        {"-ncmoe", "--n-cpu-moe"}, "N",
        "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            llm_add_n_cpu_ffn_overrides(value, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides);
        }
    ).set_env("LLAMA_ARG_N_CPU_MOE"));
    add_opt(common_arg(
        {"--moe-cache-mib"}, "N",
        "GPU cache size in MiB for the MoE experts kept in the CPU. with multiple GPUs, it is split among them like the layers (--tensor-split) (default: 0, disabled)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.moe_cache_size = (size_t) value*1024*1024;
        }
    ).set_env("LLAMA_ARG_MOE_CACHE_MIB"));
    add_opt(common_arg(
        {"--moe-cache-cpu-share"}, "F",
        string_format("share of the MoE cache misses that the CPU computes from the host experts instead of uploading them to the GPU once the cache is full, from 0 to 1 (default: %.2f)", (double) params.moe_cache_cpu_share),
        [](common_params & params, const std::string & value) {
            const float share = std::stof(value);
            if (share < 0.0f || share > 1.0f) {
                throw std::invalid_argument("invalid value");
            }
            params.moe_cache_cpu_share = share;
            params.moe_cache_fit_keep.cpu_share = true;
        }
    ).set_env("LLAMA_ARG_MOE_CACHE_CPU_SHARE"));
    add_opt(common_arg(
        {"--moe-cache-fit"},
        "pick the MoE cache arguments that are not given from the free memory and the CPUs: the experts kept in the CPU, --moe-cache-mib, --load-mode, --threads, --threads-batch, --ubatch-size and --batch-size",
        [](common_params & params) {
            params.moe_cache_fit = true;
        }
    ).set_env("LLAMA_ARG_MOE_CACHE_FIT"));
    add_opt(common_arg(
        {"-ncffn", "--n-cpu-ffn"}, "N",
        "keep the dense FFN weights of the first N layers in the CPU\n"
        "(dense models; for MoE expert weights use --n-cpu-moe)",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            llm_add_n_cpu_ffn_overrides(value, LLM_FFN_DENSE_REGEX, params.tensor_buft_overrides);
        }
    ).set_env("LLAMA_ARG_N_CPU_FFN"));
    GGML_ASSERT(params.n_gpu_layers < 0); // string_format would need to be extended for a default >= 0
    add_opt(common_arg(
        {"-ngl", "--gpu-layers", "--n-gpu-layers"}, "N",
        string_format("max. number of layers to store in VRAM, either an exact number, 'auto', or 'all' (default: %s)", params.n_gpu_layers == -1 ? "auto" : "all"),
        [](common_params & params, const std::string & value) {
            if (value == "auto") {
                params.n_gpu_layers = -1;
            } else if (value == "all") {
                params.n_gpu_layers = -2;
            } else {
                params.n_gpu_layers = std::stoi(value);
            }
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: no usable GPU found, --gpu-layers option will be ignored\n");
                fprintf(stderr, "warning: one possible reason is that llama.cpp was compiled without GPU support\n");
                fprintf(stderr, "warning: consult docs/build.md for compilation instructions\n");
            }
        }
    ).set_env("LLAMA_ARG_N_GPU_LAYERS"));
    add_opt(common_arg(
        {"-sm", "--split-mode"}, "{none,layer,row,tensor}",
        "how to split the model across multiple GPUs, one of:\n"
        "- none: use one GPU only\n"
        "- layer (default): split layers and KV across GPUs (pipelined)\n"
        "- row: split weight across GPUs by rows (parallelized)\n"
        "- tensor: split weights and KV across GPUs (parallelized, EXPERIMENTAL)",
        [](common_params & params, const std::string & value) {
            if (value == "none") {
                params.split_mode = LLAMA_SPLIT_MODE_NONE;
            } else if (value == "layer") {
                params.split_mode = LLAMA_SPLIT_MODE_LAYER;
            } else if (value == "row") {
                params.split_mode = LLAMA_SPLIT_MODE_ROW;
            } else if (value == "tensor") {
                params.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            } else {
                throw std::invalid_argument("invalid value");
            }
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: llama.cpp was compiled without support for GPU offload. Setting the split mode has no effect.\n");
            }
        }
    ).set_env("LLAMA_ARG_SPLIT_MODE"));
    add_opt(common_arg(
        {"-ts", "--tensor-split"}, "N0,N1,N2,...",
        "fraction of the model to offload to each GPU, comma-separated list of proportions, e.g. 3,1",
        [](common_params & params, const std::string & value) {
            std::string arg_next = value;

            // split string by , and /
            const std::regex regex{ R"([,/]+)" };
            std::sregex_token_iterator it{ arg_next.begin(), arg_next.end(), regex, -1 };
            std::vector<std::string> split_arg{ it, {} };
            if (split_arg.size() > llama_max_devices()) {
                throw std::invalid_argument(
                    string_format("got %zu input configs, but system only has %zu devices", split_arg.size(), llama_max_devices())
                );
            }
            for (size_t i = 0; i < llama_max_devices(); ++i) {
                if (i < split_arg.size()) {
                    params.tensor_split[i] = std::stof(split_arg[i]);
                } else {
                    params.tensor_split[i] = 0.0f;
                }
            }
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: llama.cpp was compiled without support for GPU offload. Setting a tensor split has no effect.\n");
            }
        }
    ).set_env("LLAMA_ARG_TENSOR_SPLIT"));
    add_opt(common_arg(
        {"-mg", "--main-gpu"}, "INDEX",
        string_format("the GPU to use for the model (with split-mode = none), or for intermediate results and KV (with split-mode = row) (default: %d)", params.main_gpu),
        [](common_params & params, int value) {
            params.main_gpu = value;
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: llama.cpp was compiled without support for GPU offload. Setting the main GPU has no effect.\n");
            }
        }
    ).set_env("LLAMA_ARG_MAIN_GPU"));
    add_opt(common_arg(
        { "-fit", "--fit" }, "[on|off]",
        string_format("whether to adjust unset arguments to fit in device memory ('on' or 'off', default: '%s')", params.fit_params ? "on" : "off"),
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.fit_params = true;
            } else if (is_falsey(value)) {
                params.fit_params = false;
            } else {
                throw std::runtime_error(
                    string_format("error: unknown value for --fit: '%s'\n", value.c_str()));
            }
        }
    ).set_env("LLAMA_ARG_FIT"));
    add_opt(common_arg(
        { "-fitp", "--fit-print" }, "[on|off]",
        string_format("print the estimated required memory ('on' or 'off', default: '%s')", params.fit_params_print ? "on" : "off"),
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.fit_params_print = true;
            } else if (is_falsey(value)) {
                params.fit_params_print = false;
            } else {
                throw std::runtime_error(
                    string_format("error: unknown value for --fit-print: '%s'\n", value.c_str()));
            }
        }
    ).set_examples({LLAMA_EXAMPLE_FIT_PARAMS}).set_env("LLAMA_ARG_FIT_ESTIMATE"));
    add_opt(common_arg(
        { "-fitt", "--fit-target" }, "MiB0,MiB1,MiB2,...",
        string_format("target margin per device for --fit, comma-separated list of values, "
            "single value is broadcast across all devices, default: %zu", params.fit_params_target[0]/(1024*1024)),
        [](common_params & params, const std::string & value) {
            std::string arg_next = value;

            // split string by , and /
            const std::regex regex{ R"([,/]+)" };
            std::sregex_token_iterator it{ arg_next.begin(), arg_next.end(), regex, -1 };
            std::vector<std::string> split_arg{ it, {} };
            if (split_arg.size() > llama_max_devices()) {
                throw std::invalid_argument(
                    string_format("got %zu input configs, but system only has %zu devices", split_arg.size(), llama_max_devices())
                );
            }
            if (split_arg.size() == 1) {
                std::fill(params.fit_params_target.begin(), params.fit_params_target.end(), std::stoull(split_arg[0]) * 1024*1024);
                return;
            }
            for (size_t i = 0; i < split_arg.size(); i++) {
                params.fit_params_target[i] = std::stoull(split_arg[i]) * 1024*1024;
            }
        }
    ).set_env("LLAMA_ARG_FIT_TARGET"));
    add_opt(common_arg(
        { "-fitc", "--fit-ctx" }, "N",
        string_format("minimum ctx size that can be set by --fit option, default: %" PRIu32, params.fit_params_min_ctx),
        [](common_params & params, int value) {
            params.fit_params_min_ctx = value;
        }
    ).set_env("LLAMA_ARG_FIT_CTX"));
    add_opt(common_arg(
        { "-fits", "--fit-seq" }, "N",
        string_format("sequences beyond those the context starts with to hold device memory in reserve for, so the next\n"
            "conversation can be seated without evicting one; the cost is measured per device for the loaded model.\n"
            "everything above the reserve goes to the KV pool. requires --kv-unified to matter (default: %" PRIi32 ", 0 = none)", params.fit_params_seq),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.fit_params_seq = value;
        }
    ).set_env("LLAMA_ARG_FIT_SEQ"));
    add_opt(common_arg(
        {"--check-tensors"},
        string_format("check model tensor data for invalid values (default: %s)", params.check_tensors ? "true" : "false"),
        [](common_params & params) {
            params.check_tensors = true;
        }
    ));
    add_opt(common_arg(
        {"--override-kv"}, "KEY=TYPE:VALUE,...",
        "advanced option to override model metadata by key. to specify multiple overrides, either use comma-separated values.\n"
        "types: int, float, bool, str. example: --override-kv tokenizer.ggml.add_bos_token=bool:false,tokenizer.ggml.add_eos_token=bool:false",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                if (!string_parse_kv_override(item.c_str(), params.kv_overrides)) {
                    throw std::runtime_error(string_format("error: Invalid type for KV override: %s\n", item.c_str()));
                }
            }
        }
    ));
    add_opt(common_arg(
        {"--op-offload"},
        {"--no-op-offload"},
        string_format("whether to offload host tensor operations to device (default: %s)", params.no_op_offload ? "false" : "true"),
        [](common_params & params, bool value) {
            params.no_op_offload = !value;
        }
    ));
    add_opt(common_arg(
        {"--lora"}, "FNAME",
        "path to LoRA adapter (use comma-separated values to load multiple adapters)",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.lora_adapters.push_back({ item, 1.0, "", "", nullptr });
            }
        }
        // we define this arg on both COMMON and EXPORT_LORA, so when showing help message of export-lora, it will be categorized as "example-specific" arg
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_EXPORT_LORA}));
    add_opt(common_arg(
        {"--lora-scaled"}, "FNAME:SCALE,...",
        "path to LoRA adapter with user defined scaling (format: FNAME:SCALE,...)\n"
        "note: use comma-separated values",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                auto parts = string_split<std::string>(item, ':');
                if (parts.size() != 2) {
                    throw std::invalid_argument("lora-scaled format: FNAME:SCALE");
                }
                params.lora_adapters.push_back({ parts[0], std::stof(parts[1]), "", "", nullptr });
            }
        }
        // we define this arg on both COMMON and EXPORT_LORA, so when showing help message of export-lora, it will be categorized as "example-specific" arg
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_EXPORT_LORA}));
    add_opt(common_arg(
        {"--control-vector"}, "FNAME",
        "add a control vector\nnote: use comma-separated values to add multiple control vectors",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.control_vectors.push_back({ 1.0f, item, });
            }
        }
    ));
    add_opt(common_arg(
        {"--control-vector-scaled"}, "FNAME:SCALE,...",
        "add a control vector with user defined scaling SCALE\n"
        "note: use comma-separated values (format: FNAME:SCALE,...)",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                auto parts = string_split<std::string>(item, ':');
                if (parts.size() != 2) {
                    throw std::invalid_argument("control-vector-scaled format: FNAME:SCALE");
                }
                params.control_vectors.push_back({ std::stof(parts[1]), parts[0] });
            }
        }
    ));
    add_opt(common_arg(
        {"--control-vector-layer-range"}, "START", "END",
        "layer range to apply the control vector(s) to, start and end inclusive",
        [](common_params & params, const std::string & start, const std::string & end) {
            params.control_vector_layer_start = std::stoi(start);
            params.control_vector_layer_end = std::stoi(end);
        }
    ));
    add_opt(common_arg(
        {"-a", "--alias"}, "STRING",
        "set model name aliases, comma-separated (to be used by API)",
        [](common_params & params, const std::string & value) {
            for (auto & alias : string_split<std::string>(value, ',')) {
                alias = string_strip(alias);
                if (!alias.empty()) {
                    params.model_alias.insert(alias);
                }
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ALIAS"));
    add_opt(common_arg(
        {"--tags"}, "STRING",
        "set model tags, comma-separated (informational, not used for routing)",
        [](common_params & params, const std::string & value) {
            for (auto & tag : string_split<std::string>(value, ',')) {
                tag = string_strip(tag);
                if (!tag.empty()) {
                    params.model_tags.insert(tag);
                }
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TAGS"));
    add_opt(common_arg(
        {"-m", "--model"}, "FNAME",
        ex == LLAMA_EXAMPLE_EXPORT_LORA
            ? "model path from which to load base model"
            : "model path to load",
        [](common_params & params, const std::string & value) {
            params.model.path = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_EXPORT_LORA, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_MODEL"));
    add_opt(common_arg(
        {"--ple", "--shard"}, "FNAME,...",
        "extra GGUF shards for the model, comma separated; may be given more than once\n"
        "paths may live anywhere, including on different drives; --ple is an alias for --shard",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                params.model.shards.push_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON}).set_env("LLAMA_ARG_SHARD"));
    add_opt(common_arg(
        {"-mu", "--model-url"}, "MODEL_URL",
        "model download url (default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.url = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_MODEL_URL"));
    add_opt(common_arg(
        { "-dr", "--docker-repo" }, "[<repo>/]<model>[:quant]",
        "Docker Hub model repository. repo is optional, default to ai/. quant is optional, default to :latest.\n"
        "example: gemma3\n"
        "(default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.docker_repo = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_DOCKER_REPO"));
    add_opt(common_arg(
        {"-hf", "-hfr", "--hf-repo"}, "<user>/<model>[:quant]",
        "Hugging Face model repository; quant is optional, case-insensitive, default to Q4_K_M, or falls back to the first file in the repo if Q4_K_M doesn't exist.\n"
        "mmproj is also downloaded automatically if available. to disable, add --no-mmproj\n"
        "example: ggml-org/GLM-4.7-Flash-GGUF:Q4_K_M\n"
        "(default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.hf_repo = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_HF_REPO"));
    add_opt(common_arg(
        {"-hff", "--hf-file"}, "FILE",
        "Hugging Face model file. If specified, it will override the quant in --hf-repo (default: unused)",
        [](common_params & params, const std::string & value) {
            params.model.hf_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_HF_FILE"));
    add_opt(common_arg(
        {"-hft", "--hf-token"}, "TOKEN",
        "Hugging Face access token (default: value from HF_TOKEN environment variable)",
        [](common_params & params, const std::string & value) {
            params.hf_token = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("HF_TOKEN"));
    add_opt(common_arg(
        {"--mtp"},
        "also download the multi-token prediction (MTP) head, if available (default: unused)",
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        }
    ).set_examples({LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--dflash"},
        "also download the DFlash sidecar, if available (default: unused)",
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        }
    ).set_examples({LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--eagle3"},
        "also download the Eagle3 sidecar, if available (default: unused)",
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3);
        }
    ).set_examples({LLAMA_EXAMPLE_DOWNLOAD}));
    add_opt(common_arg(
        {"--context-file"}, "FNAME",
        "file to load context from (use comma-separated values to specify multiple files)",
        [](common_params & params, const std::string & value) {
            for (const auto & item : parse_csv_row(value)) {
                std::ifstream file(item, std::ios::binary);
                if (!file) {
                    throw std::runtime_error(string_format("error: failed to open file '%s'\n", item.c_str()));
                }
                params.context_files.push_back(item);
            }
        }
    ).set_examples({LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--chunk-size"}, "N",
        string_format("minimum length of embedded text chunks (default: %d)", params.chunk_size),
        [](common_params & params, int value) {
            params.chunk_size = value;
        }
    ).set_examples({LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--chunk-separator"}, "STRING",
        string_format("separator between chunks (default: '%s')", params.chunk_separator.c_str()),
        [](common_params & params, const std::string & value) {
            params.chunk_separator = value;
        }
    ).set_examples({LLAMA_EXAMPLE_RETRIEVAL}));
    add_opt(common_arg(
        {"--junk"}, "N",
        string_format("number of times to repeat the junk text (default: %d)", params.n_junk),
        [](common_params & params, int value) {
            params.n_junk = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PASSKEY, LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"--pos"}, "N",
        string_format("position of the passkey in the junk text (default: %d)", params.i_pos),
        [](common_params & params, int value) {
            params.i_pos = value;
        }
    ).set_examples({LLAMA_EXAMPLE_PASSKEY}));
    add_opt(common_arg(
        {"-o", "--output", "--output-file"}, "FNAME",
        string_format("output file (default: '%s')", params.out_file.c_str()),
        [](common_params & params, const std::string & value) {
            params.out_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX, LLAMA_EXAMPLE_CVECTOR_GENERATOR, LLAMA_EXAMPLE_EXPORT_LORA, LLAMA_EXAMPLE_TTS, LLAMA_EXAMPLE_FINETUNE,
                    LLAMA_EXAMPLE_RESULTS, LLAMA_EXAMPLE_EXPORT_GRAPH_OPS, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"-ofreq", "--output-frequency"}, "N",
        string_format("output the imatrix every N iterations (default: %d)", params.n_out_freq),
        [](common_params & params, int value) {
            params.n_out_freq = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--output-format"}, "{gguf,dat}",
        string_format("output format for imatrix file (default: %s)", params.imat_dat > 0 ? "dat" : "gguf"),
        [](common_params & params, const std::string & value) {
            /**/ if (value == "gguf") { params.imat_dat = -1; }
            else if (value == "dat")  { params.imat_dat = 1;  }
            else { throw std::invalid_argument("invalid output format"); }
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--save-frequency"}, "N",
        string_format("save an imatrix copy every N iterations (default: %d)", params.n_save_freq),
        [](common_params & params, int value) {
            params.n_save_freq = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--process-output"},
        string_format("collect data for the output tensor (default: %s)", params.process_output ? "true" : "false"),
        [](common_params & params) {
            params.process_output = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--nextn"},
        string_format("collect data for MTP/NextN layers (default: %s)", params.load_mtp ? "true" : "false"),
        [](common_params & params) {
            params.load_mtp = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--ppl"},
        {"--no-ppl"},
        string_format("whether to compute perplexity (default: %s)", params.compute_ppl ? "true" : "false"),
        [](common_params & params, bool value) {
            params.compute_ppl = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--chunk", "--from-chunk"}, "N",
        string_format("start processing the input from chunk N (default: %d)", params.i_chunk),
        [](common_params & params, int value) {
            params.i_chunk = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--show-statistics"},
        string_format("show imatrix statistics and then exit (default: %s)", params.show_statistics ? "true" : "false"),
        [](common_params & params) {
            params.show_statistics = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--parse-special"},
        string_format("parse special tokens (chat, tool, etc) (default: %s)", params.parse_special ? "true" : "false"),
        [](common_params & params) {
            params.parse_special = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--dkl-probe"},
        string_format("measure the degrade-one delta-KL of each tensor (default: %s)", params.dkl_probe ? "true" : "false"),
        [](common_params & params) {
            params.dkl_probe = true;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--probe-chunks"}, "N",
        string_format("number of chunks the probe scores per tensor (default: %d)", params.n_probe_chunks),
        [](common_params & params, int value) {
            params.n_probe_chunks = value;
        }
    ).set_examples({LLAMA_EXAMPLE_IMATRIX}));
    add_opt(common_arg(
        {"--ids"},
        string_format("only print the token IDs, in a Python-parseable list form like [1, 2, 3] (default: %s)", params.tokenize_ids ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_ids = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--stdin"},
        string_format("read the prompt from stdin (takes precedence over -f/--file and -p/--prompt) (default: %s)", params.tokenize_stdin ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_stdin = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--no-bos"},
        string_format("do not add a BOS token to the prompt, even if the model normally uses one (default: %s)", params.tokenize_no_bos ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_no_bos = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--no-parse-special"},
        string_format("do not parse special tokens (chat, tool, etc) (default: %s)", !params.parse_special ? "true" : "false"),
        [](common_params & params) {
            params.parse_special = false;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"--show-count"},
        string_format("print the total number of tokens (default: %s)", params.tokenize_show_count ? "true" : "false"),
        [](common_params & params) {
            params.tokenize_show_count = true;
        }
    ).set_examples({LLAMA_EXAMPLE_TOKENIZE}));
    add_opt(common_arg(
        {"-pps"},
        string_format("is the prompt shared across parallel sequences (default: %s)", params.is_pp_shared ? "true" : "false"),
        [](common_params & params) {
            params.is_pp_shared = true;
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH, LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"-tgs"},
        string_format("is the text generation separated across the different sequences (default: %s)", params.is_tg_separate ? "true" : "false"),
        [](common_params & params) {
            params.is_tg_separate = true;
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH, LLAMA_EXAMPLE_PARALLEL}));
    add_opt(common_arg(
        {"-npp"}, "n0,n1,...",
        "number of prompt tokens",
        [](common_params & params, const std::string & value) {
            auto p = string_split<int>(value, ',');
            params.n_pp.insert(params.n_pp.end(), p.begin(), p.end());
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"-ntg"}, "n0,n1,...",
        "number of text generation tokens",
        [](common_params & params, const std::string & value) {
            auto p = string_split<int>(value, ',');
            params.n_tg.insert(params.n_tg.end(), p.begin(), p.end());
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"-npl"}, "n0,n1,...",
        "number of parallel prompts",
        [](common_params & params, const std::string & value) {
            auto p = string_split<int>(value, ',');
            params.n_pl.insert(params.n_pl.end(), p.begin(), p.end());
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"--embd-normalize"}, "N",
        string_format("normalisation for embeddings (default: %d) (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm)", params.embd_normalize),
        [](common_params & params, int value) {
            params.embd_normalize = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--embd-output-format"}, "FORMAT",
        "empty = default, \"array\" = [[],[]...], \"json\" = openai style, \"json+\" = same \"json\" + cosine similarity matrix, \"raw\" = plain whitespace-delimited output (one embedding per line)",
        [](common_params & params, const std::string & value) {
            params.embd_out = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--embd-separator"}, "STRING",
        "separator of embeddings (default \\n) for example \"<#sep#>\"",
        [](common_params & params, const std::string & value) {
            params.embd_sep = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--cls-separator"}, "STRING",
        "separator of classification sequences (default \\t) for example \"<#seq#>\"",
        [](common_params & params, const std::string & value) {
            params.cls_sep = value;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING}));
    add_opt(common_arg(
        {"--host"}, "HOST",
        string_format("IP addresses to listen on, comma-separated, or UNIX socket paths ending in .sock; with multiple TCP addresses, :: binds IPv6 only; overlapping addresses result in undefined behavior (default: %s)", params.hostnames[0].c_str()),
        [](common_params & params, const std::string & value) {
            params.hostnames.clear();
            for (auto & host : parse_csv_row(value)) {
                host = string_strip(host);
                if (!host.empty()) {
                    params.hostnames.push_back(host);
                }
            }
            if (params.hostnames.empty()) {
                throw std::invalid_argument("--host requires at least one address");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_HOST"));
    add_opt(common_arg(
        {"--port"}, "PORT",
        string_format("port to listen (default: %d)", params.port),
        [](common_params & params, int value) {
            params.port = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PORT"));
    add_opt(common_arg(
        {"--reuse-port"},
        string_format("allow multiple sockets to bind to the same port (default: %s)", params.reuse_port ? "enabled" : "disabled"),
        [](common_params & params) {
            params.reuse_port = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_REUSE_PORT"));
    add_opt(common_arg(
        {"--path"}, "PATH",
        string_format("path to serve static files from (default: %s)", params.public_path.c_str()),
        [](common_params & params, const std::string & value) {
            params.public_path = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_STATIC_PATH"));
    add_opt(common_arg(
        {"--cors-origins"}, "ORIGINS",
        string_format(
            "comma-separated list of allowed origins for CORS (default: %s)\n"
            "if set to special value 'localhost', only allow same-origin requests (e.g. the built-in UI)",
        params.cors_origins.c_str()),
        [](common_params & params, const std::string & value) {
            params.cors_origins = value;
            params.cors_origins_explicit = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_ORIGINS"));
    add_opt(common_arg(
        {"--cors-methods"}, "METHODS",
        string_format("comma-separated list of allowed methods for CORS (default: %s)", params.cors_methods.c_str()),
        [](common_params & params, const std::string & value) {
            params.cors_methods = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_METHODS"));
    add_opt(common_arg(
        {"--cors-headers"}, "HEADERS",
        string_format("comma-separated list of allowed headers for CORS (default: %s)", params.cors_headers.c_str()),
        [](common_params & params, const std::string & value) {
            params.cors_headers = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_HEADERS"));
    add_opt(common_arg(
        {"--cors-credentials"},
        {"--no-cors-credentials"},
        string_format(
            "whether to allow credentials for CORS (default: %s)\n"
            "note: if this is enabled and --cors-origins is set to * (default), the Origin header will be echoed back, and credentials will always be allowed",
        params.cors_credentials ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cors_credentials = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CORS_CREDENTIALS"));
    add_opt(common_arg(
        {"--api-prefix"}, "PREFIX",
        string_format("prefix path the server serves from, without the trailing slash (default: %s)", params.api_prefix.c_str()),
        [](common_params & params, const std::string & value) {
            params.api_prefix = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_API_PREFIX"));
    add_opt(common_arg(
        {"--ui-config", "--webui-config"}, "JSON",
        "JSON that provides default UI settings (overrides UI defaults)",
        [](common_params & params, const std::string & value) {
            params.ui_config_json = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_CONFIG"));
    add_opt(common_arg(
        {"--ui-config-file", "--webui-config-file"}, "PATH",
        "JSON file that provides default UI settings (overrides UI defaults)",
        [](common_params & params, const std::string & value) {
            params.ui_config_json = read_file(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_CONFIG_FILE"));
    add_opt(common_arg(
        {"--ui-mcp-proxy", "--webui-mcp-proxy"},
        {"--no-ui-mcp-proxy", "--no-webui-mcp-proxy"},
        "experimental: whether to enable MCP CORS proxy, for Llama Chat to reach public MCP servers without CORS headers; local and private addresses are refused unless --ui-mcp-proxy-allow-private-urls is set - do not enable in untrusted environments (default: disabled)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, bool value) {
            params.ui_mcp_proxy = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_MCP_PROXY"));
    add_opt(common_arg(
        {"--ui-mcp-proxy-allow-private-urls"},
        "allow the MCP CORS proxy to reach local or private addresses (e.g. MCP servers on localhost or LAN) - anyone who can reach the proxy can then reach your local network (default: disabled, only public addresses)\n"
        "note: only has effect with --ui-mcp-proxy",
        [](common_params & params) {
            params.ui_mcp_proxy_allow_private_urls = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_MCP_PROXY_ALLOW_PRIVATE_URLS"));
    add_opt(common_arg(
        {"--tools"}, "TOOL1,TOOL2,...",
        "experimental: whether to enable built-in tools for AI agents - do not enable in untrusted environments (default: no tools)\n"
        "specify \"all\" to enable all tools\n"
        "available tools: read_file, file_glob_search, grep_search, exec_shell_command, write_file, edit_file, get_info\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, const std::string & value) {
            params.server_tools = parse_csv_row(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TOOLS"));
    add_opt(common_arg(
        {"--tools-runtime"}, "OPTION",
        "experimental: run tools in a separate runtime environment (default: none, use host environment)\n"
        "available options:\n"
        "  'docker:<image>', 'podman:<image>': spin up a new container and reuse it for all invocations, clean up on server exit\n"
        "  'docker-container:<id>', 'podman-container:<id>': use an existing container by ID, won't stop on server exit\n"
        "  'ssh:<target>': run tools on a remote POSIX host over SSH, key-based auth and a trusted host key are required\n",
        [](common_params & params, const std::string & value) {
            params.server_tools_runtime = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TOOLS_RUNTIME"));
    add_opt(common_arg(
        {"--allow-unauthenticated-tools"},
        "allow server tools, MCP servers or MCP proxy on a non-loopback address without an API key - only for trusted networks (default: disabled)",
        [](common_params & params) {
            params.server_tools_allow_unauth = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ALLOW_UNAUTHENTICATED_TOOLS"));
    add_opt(common_arg(
        {"--mcp-servers-config"}, "PATH",
        "experimental: path to JSON file with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments (default: none)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, const std::string & value) {
            params.mcp_servers_config = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MCP_SERVERS_CONFIG"));
    add_opt(common_arg(
        {"--mcp-servers-json"}, "JSON",
        "experimental: inline JSON with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments (default: none)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, const std::string & value) {
            params.mcp_servers_json = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MCP_SERVERS_JSON"));
    add_opt(common_arg(
        {"-ag", "--agent"},
        {"-no-ag", "--no-agent"},
        "whether to enable CORS proxy and all built-in tools - do not enable in untrusted environments (default: disabled)\n"
        "note: for security reasons, this will limit --cors-origins to localhost by default",
        [](common_params & params, bool value) {
            if (value) {
                params.server_tools = {"all"};
                params.ui_mcp_proxy = true;
            } else {
                params.server_tools.clear();
                params.ui_mcp_proxy = false;
            }
            // note: do not modify cors_origins here, as the options are not evaluated in order (user may explicitly set --cors-origins before --agent)
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_AGENT"));
    add_opt(common_arg(
        {"--ui-agent"},
        "deprecated and ignored: Llama Chat offers the browser's tools and MCP servers on any llama-server",
        [](common_params &) {
            LOG_WRN("DEPRECATED: --ui-agent is ignored, Llama Chat no longer needs it\n");
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI_AGENT"));
    add_opt(common_arg(
        {"--ui", "--webui"},
        {"--no-ui", "--no-webui"},
        string_format("whether to enable Llama Chat, the built-in chat app (default: %s)", params.ui ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.ui = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_UI"));
    add_opt(common_arg(
        {"--connect"},
        string_format("(experimental) open a peer-to-peer tunnel for server using llama-connect (default: %s)", params.server_connect ? "enabled" : "disabled"),
        [](common_params & params) {
            params.server_connect = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CONNECT"));
    add_opt(common_arg(
        {"--connect-code"}, "CODE",
        "manually specify a 40-character code for --connect (default: generate a new one for each run)",
        [](common_params & params, const std::string & value) {
            std::string val = value;
            string_replace_all(val, "-", "");
            string_replace_all(val, " ", "");
            if (val.size() != 40) {
                throw std::invalid_argument(string_format("error: invalid connect code '%s', must be 40 characters\n", value.c_str()));
            }
            params.server_connect_code = val;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CONNECT_CODE"));
    add_opt(common_arg(
        {"--embedding", "--embeddings"},
        string_format("restrict to only support embedding use case; use only with dedicated embedding models (default: %s)", params.embedding ? "enabled" : "disabled"),
        [](common_params & params) {
            params.embedding = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_DEBUG}).set_env("LLAMA_ARG_EMBEDDINGS"));
    add_opt(common_arg(
        {"--rerank", "--reranking"},
        string_format("enable reranking endpoint on server (default: %s)", "disabled"),
        [](common_params & params) {
            params.embedding = true;
            params.pooling_type = LLAMA_POOLING_TYPE_RANK;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_RERANKING"));
    add_opt(common_arg(
        {"--api-key"}, "KEY",
        "API key to use for authentication, multiple keys can be provided as a comma-separated list (default: none)",
        [](common_params & params, const std::string & value) {
            for (const auto & key : parse_csv_row(value)) {
                if (!key.empty()) {
                    params.api_keys.push_back(key);
                }
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_API_KEY"));
    add_opt(common_arg(
        {"--api-key-file"}, "FNAME",
        "path to file containing API keys, one per line; lines starting with a hash are treated as comments (default: none)",
        [](common_params & params, const std::string & value) {
            std::ifstream key_file(value);
            if (!key_file) {
                throw std::runtime_error(string_format("error: failed to open file '%s'\n", value.c_str()));
            }
            std::string key;
            while (std::getline(key_file, key)) {
                if (!key.empty() && key[0] != '#') {
                    params.api_keys.push_back(key);
                }
            }
            key_file.close();
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_API_KEY_FILE"));
    add_opt(common_arg(
        {"--ssl-key-file"}, "FNAME",
        "path to file a PEM-encoded SSL private key",
        [](common_params & params, const std::string & value) {
            params.ssl_file_key = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SSL_KEY_FILE"));
    add_opt(common_arg(
        {"--ssl-cert-file"}, "FNAME",
        "path to file a PEM-encoded SSL certificate",
        [](common_params & params, const std::string & value) {
            params.ssl_file_cert = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SSL_CERT_FILE"));
    add_opt(common_arg(
        {"--chat-template-kwargs"}, "STRING",
        "sets additional params for the json template parser, must be a valid json object string, e.g. '{\"key1\":\"value1\",\"key2\":\"value2\"}'",
        [](common_params & params, const std::string & value) {
            auto parsed = json::parse(value);
            for (const auto & item : parsed.items()) {
                if (item.key() == "enable_thinking") {
                    LOG_WRN("Setting 'enable_thinking' via --chat-template-kwargs is deprecated. "
                            "Use --reasoning on / --reasoning off instead.\n");
                }
                if (item.key() == "preserve_reasoning") {
                    LOG_WRN("Setting 'preserve_reasoning' via --chat-template-kwargs is deprecated. "
                            "Use --reasoning-preserve / --no-reasoning-preserve instead.\n");
                }
                params.default_template_kwargs[item.key()] = item.value().dump();
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_CHAT_TEMPLATE_KWARGS"));
    add_opt(common_arg(
        {"-to", "--timeout"}, "N",
        string_format("server read/write timeout in seconds (default: %d)", params.timeout_read),
        [](common_params & params, int value) {
            params.timeout_read  = value;
            params.timeout_write = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TIMEOUT"));
    add_opt(common_arg(
        {"--sse-ping-interval"}, "N",
        string_format("server SSE ping interval in seconds (-1 = disabled, default: %d)", params.sse_ping_interval),
        [](common_params & params, int value) {
            params.sse_ping_interval = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SSE_PING_INTERVAL"));
    add_opt(common_arg(
        {"--threads-http"}, "N",
        string_format("number of threads used to process HTTP requests (default: %d)", params.n_threads_http),
        [](common_params & params, int value) {
            params.n_threads_http = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_THREADS_HTTP"));
    add_opt(common_arg(
        {"--malloc-arena-max"}, "N",
        "[malloc-arena-max] glibc gives a thread that mallocs while every arena is busy an arena of its own, and an "
        "arena keeps its high-water mark for the life of the process: the HTTP and worker threads of a server under "
        "load hold one each. N bounds the count (mallopt M_ARENA_MAX, before any thread exists); -1 = 8 under "
        "--mem-static, glibc's own (8 x the cores) otherwise, 0 = glibc's own",
        [](common_params & params, int value) {
            params.malloc_arena_max = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MALLOC_ARENA_MAX"));
    add_opt(common_arg(
        {"--http-admit"}, "N",
        string_format("[admit] POSTs of 64 KiB or more are parsed, rendered and tokenized only once admitted against "
            "--http-admit-mib; the rest wait holding their raw body. A request leaves the count once its work is posted. "
            "Interactive before batch (X-Llama-Priority), then arrival order. -1 = bytes only, N > 0 = also at most N "
            "requests, 0 = no gate (default: %d)", params.http_admit),
        [](common_params & params, int value) {
            params.http_admit = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_HTTP_ADMIT"));
    add_opt(common_arg(
        {"--http-admit-mib"}, "N",
        string_format("[admit] raw request bytes being parsed past the gate at once; one request alone is always "
            "admitted (default: %d)", params.http_admit_mib),
        [](common_params & params, int value) {
            params.http_admit_mib = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_HTTP_ADMIT_MIB"));
    add_opt(common_arg(
        {"--media-store-chunks"}, "N",
        string_format("[media-store] decoded image/audio chunks the server holds at once, shared by every prompt; its "
            "byte cap is N times the largest chunk the projector makes. A request whose media does not fit waits. "
            "0 = no store and no cap (default: %d)", params.media_store_chunks),
        [](common_params & params, int value) {
            params.media_store_chunks = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEDIA_STORE_CHUNKS"));
    add_opt(common_arg(
        {"--media-store-mib"}, "N",
        string_format("[media-store] the media store's byte cap instead of the one --media-store-chunks gives (default: %d)",
            params.media_store_mib),
        [](common_params & params, int value) {
            params.media_store_mib = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEDIA_STORE_MIB"));
    add_opt(common_arg(
        {"--http-wait-mib"}, "N",
        string_format("[admit] raw request bytes the waiting requests may hold; a request over it is answered 503 with "
            "Retry-After. 0 = no cap (default: %d)", params.http_wait_mib),
        [](common_params & params, int value) {
            params.http_wait_mib = std::max(0, value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_HTTP_WAIT_MIB"));
    add_opt(common_arg(
        {"--cache-prompt"},
        {"--no-cache-prompt"},
        string_format("whether to enable prompt caching (default: %s)", params.cache_prompt ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.cache_prompt = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_PROMPT"));
    add_opt(common_arg(
        {"--cache-reuse"}, "N",
        string_format(
            "min chunk size to attempt reusing from the cache via KV shifting, requires prompt caching to be enabled (default: %d)\n"
            "[(card)](https://ggml.ai/f0.png)", params.n_cache_reuse
        ),
        [](common_params & params, int value) {
            params.n_cache_reuse = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CACHE_REUSE"));
    add_opt(common_arg(
        {"--metrics"},
        string_format("enable prometheus compatible metrics endpoint (default: %s)", params.endpoint_metrics ? "enabled" : "disabled"),
        [](common_params & params) {
            params.endpoint_metrics = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ENDPOINT_METRICS"));
    add_opt(common_arg(
        {"--sched-explain"}, "N",
        string_format("[sched] keep the last N scheduling decisions as EXPLAIN records at GET /sched/explain: candidates, "
            "the rule that pruned each, the estimates and the choice (default: %d, 0 = off). Observation only",
            params.sched_explain),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--sched-explain must be >= 0");
            }
            params.sched_explain = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SCHED_EXPLAIN"));
    add_opt(common_arg(
        {"--sched-explain-log"},
        "[sched] log one compact line per EXPLAIN record (needs --sched-explain)",
        [](common_params & params) {
            params.sched_explain_log = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SCHED_EXPLAIN_LOG"));
    add_opt(common_arg(
        {"--sched-priced-pause"},
        "[priced-pause] under --pool-admit wait, a returning conversation that waits for pool cells may pause one running\n"
        "generation once it has waited the priced bound B (the cheapest pause's tail write, restore and lost decode\n"
        "time per waiter unblocked) and the cells' reservation is still further away than B. Waiting stays the first move\n"
        "(default: disabled)",
        [](common_params & params) {
            params.sched_priced_pause = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SCHED_PRICED_PAUSE"));
    add_opt(common_arg(
        {"--sched-stats"},
        "[sched] collect moving rates per shape (prefill tok/s by depth, decode ms by rows, restore GB/s, move, park "
        "and resume ms) with a trust measure, at GET /sched/stats and /metrics. Observation only",
        [](common_params & params) {
            params.sched_stats = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SCHED_STATS"));
    add_opt(common_arg(
        {"--sched-shadow"},
        "[sched] beside each recorded decision, compute what the cost model would choose and count the "
        "disagreements; never changes a decision (implies --sched-stats)",
        [](common_params & params) {
            params.sched_shadow = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SCHED_SHADOW"));
    add_opt(common_arg(
        {"--props"},
        string_format("enable changing global properties via POST /props (default: %s)", params.endpoint_props ? "enabled" : "disabled"),
        [](common_params & params) {
            params.endpoint_props = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ENDPOINT_PROPS"));
    add_opt(common_arg(
        {"--slots"},
        {"--no-slots"},
        string_format("expose slots monitoring endpoint (default: %s)", params.endpoint_slots ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.endpoint_slots = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_ENDPOINT_SLOTS"));
    add_opt(common_arg(
        {"--delta-turns"},
        {"--no-delta-turns"},
        string_format("stateful delta turns: a chat request may send previous_response_id and only its new messages, docs/delta-turns.md (default: %s)", params.delta_turns ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.delta_turns = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_DELTA_TURNS"));
    add_opt(common_arg(
        {"--delta-turns-mib"}, "N",
        "unused, kept so launchers that pass it still start: delta-turn records ride the prompt cache's entries and records",
        [](common_params & params, int value) {
            params.delta_turns_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_DELTA_TURNS_MIB"));
    add_opt(common_arg(
        {"--delta-peer-wait-ms"}, "N",
        string_format("[delta-peer] a delta id this box holds no state for is asked of the --cache-tier-peer-url boxes: the "
            "one holding it writes its state, and the request waits for the record while a peer is writing it or still "
            "running its turn, at most N ms. 0 = answer 409 unknown_id at once (default: %d)", params.delta_peer_wait_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--delta-peer-wait-ms must be non-negative");
            }
            params.delta_peer_wait_ms = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_DELTA_PEER_WAIT_MS"));
    add_opt(common_arg(
        {"--delta-durable-ms"}, "N",
        string_format("[delta-durable] with a disk tier, the final event of a turn carries its delta id only once the turn's "
            "record is on a disk (here, or forwarded to its owner and taken). Past N ms it goes with response_id null and "
            "the next turn is a full request. 0 = the id goes at once (default: %d)", params.delta_durable_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--delta-durable-ms must be non-negative");
            }
            params.delta_durable_ms = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_DELTA_DURABLE_MS"));
    add_opt(common_arg(
        {"--delta-hold-mib"}, "N",
        string_format("[delta-durable] a ceiling in MiB on the finals held in RAM until their turn's record lands: "
            "past it a final goes at once without its id, as it does when the time bound expires. 0 = hold nothing "
            "(default: %d)", params.delta_hold_mib),
        [](common_params & params, int value) {
            params.delta_hold_mib = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_DELTA_HOLD_MIB"));
    add_opt(common_arg(
        {"--slot-save-path"}, "PATH",
        "path to save slot kv cache (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.slot_save_path = value;
            if (!fs_is_directory(params.slot_save_path)) {
                throw std::invalid_argument("not a directory: " + value);
            }
            // if doesn't end with DIRECTORY_SEPARATOR, add it
            if (!params.slot_save_path.empty() && params.slot_save_path[params.slot_save_path.size() - 1] != DIRECTORY_SEPARATOR) {
                params.slot_save_path += DIRECTORY_SEPARATOR;
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SLOT_SAVE_PATH"));
    add_opt(common_arg(
        {"--media-path"}, "PATH",
        "directory for loading local media files; files can be accessed via file:// URLs using relative paths (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.media_path = value;
            if (!fs_is_directory(params.media_path)) {
                throw std::invalid_argument("not a directory: " + value);
            }
            // if doesn't end with DIRECTORY_SEPARATOR, add it
            if (!params.media_path.empty() && params.media_path[params.media_path.size() - 1] != DIRECTORY_SEPARATOR) {
                params.media_path += DIRECTORY_SEPARATOR;
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--media-allow-private-urls"},
        "allow http(s) media URLs (e.g. image_url) that point to local or private addresses (default: disabled, only public addresses)",
        [](common_params & params) {
            params.media_allow_private_urls = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS"));
    add_opt(common_arg(
        {"--models-dir"}, "PATH",
        "directory containing models for the router server (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.models_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_DIR"));
    add_opt(common_arg(
        {"--models-preset"}, "PATH",
        "path to INI file containing model presets for the router server (default: disabled)",
        [](common_params & params, const std::string & value) {
            params.models_preset = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_PRESET"));
    add_opt(common_arg(
        {"--models-max"}, "N",
        string_format("for router server, maximum number of models to load simultaneously (default: %d, 0 = unlimited)", params.models_max),
        [](common_params & params, int value) {
            params.models_max = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_MAX"));
    add_opt(common_arg(
        {"--models-memory-margin"}, "N",
        string_format("for router server, MiB of device memory to keep free per device, unload LRU models until a new one fits (default: %d, 0 = disabled)", params.models_memory_margin),
        [](common_params & params, int value) {
            params.models_memory_margin = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_MEMORY_MARGIN"));
    add_opt(common_arg(
        {"--service-sock"}, "PATH",
        "for router server, UNIX socket (ending in .sock) of the service API used by 'llama service' (default: disabled)",
        [](common_params & params, const std::string & value) {
            if (!string_ends_with(value, ".sock")) {
                throw std::invalid_argument("--service-sock path must end with .sock");
            }
            // service.json keeps the path for clients started from any directory
            params.service_sock = std::filesystem::absolute(value).string();
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SERVICE_SOCK"));
    add_opt(common_arg(
        {"--models-autoload"},
        {"--no-models-autoload"},
        string_format("for router server, whether to automatically load models (default: %s)", params.models_autoload ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.models_autoload = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_MODELS_AUTOLOAD"));
    add_opt(common_arg(
        {"--jinja"},
        {"--no-jinja"},
        string_format("whether to use jinja template engine for chat (default: %s)", params.use_jinja ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.use_jinja = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_MTMD}).set_env("LLAMA_ARG_JINJA"));
    add_opt(common_arg(
        {"--prompt-hints"}, "[on|off]",
        string_format("add tool-choice hints to chat prompts ('on' or 'off', default: '%s')", params.prompt_hints ? "on" : "off"),
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.prompt_hints = true;
            } else if (is_falsey(value)) {
                params.prompt_hints = false;
            } else {
                throw std::invalid_argument("error: expected 'on' or 'off'");
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PROMPT_HINTS"));
    add_opt(common_arg(
        {"--reasoning-format"}, "FORMAT",
        "controls whether thought tags are allowed and/or extracted from the response, and in which format they're returned; one of:\n"
        "- none: leaves thoughts unparsed in `message.content`\n"
        "- deepseek: puts thoughts in `message.reasoning_content`\n"
        "- deepseek-legacy: keeps `<think>` tags in `message.content` while also populating `message.reasoning_content`\n"
        "(default: auto)",
        [](common_params & params, const std::string & value) {
            params.reasoning_format = common_reasoning_format_from_name(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_THINK"));
    add_opt(common_arg(
        {"-rea", "--reasoning"}, "[on|off|auto]",
        "Use reasoning/thinking in the chat ('on', 'off', or 'auto', default: 'auto' (detect from template))",
        [](common_params & params, const std::string & value) {
            if (is_truthy(value)) {
                params.enable_reasoning = 1;
                params.default_template_kwargs["enable_thinking"] = "true";
            } else if (is_falsey(value)) {
                params.enable_reasoning = 0;
                params.default_template_kwargs["enable_thinking"] = "false";
            } else if (is_autoy(value)) {
                params.enable_reasoning = -1;
            } else {
                throw std::invalid_argument(
                    string_format("error: unknown value for --reasoning: '%s'\n", value.c_str()));
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_REASONING"));
    add_opt(common_arg(
        {"--reasoning-effort"}, "LEVEL",
        "reasoning effort level given to the chat template: 'default' to keep the template default,\n"
        "or a level such as 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max' (default: default)",
        [](common_params & params, const std::string & value) {
            if (value == "default") {
                params.default_template_kwargs.erase("reasoning_effort");
            } else {
                params.default_template_kwargs["reasoning_effort"] = json(value).dump();
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_REASONING_EFFORT"));
    add_opt(common_arg(
        {"--reasoning-budget"}, "N",
        "token budget for thinking: -1 for unrestricted, 0 for immediate end, N>0 for token budget (default: -1)",
        [](common_params & params, int value) {
            if (value < -1) { throw std::invalid_argument("invalid value"); }
            params.sampling.reasoning_budget_tokens = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_THINK_BUDGET"));
    add_opt(common_arg(
        {"--reasoning-budget-low", "--thinking-budget-low"}, "N",
        "token budget for thinking of a request with reasoning effort 'minimal' or 'low' and no budget of its own,\n"
        "-1 to use --reasoning-budget (default: -1)",
        [](common_params & params, int value) {
            if (value < -1) { throw std::invalid_argument("invalid value"); }
            params.sampling.reasoning_budget_low = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_THINK_BUDGET_LOW"));
    add_opt(common_arg(
        {"--reasoning-budget-medium", "--thinking-budget-medium"}, "N",
        "token budget for thinking of a request with reasoning effort 'medium' and no budget of its own,\n"
        "-1 to use --reasoning-budget (default: -1)",
        [](common_params & params, int value) {
            if (value < -1) { throw std::invalid_argument("invalid value"); }
            params.sampling.reasoning_budget_medium = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_THINK_BUDGET_MEDIUM"));
    add_opt(common_arg(
        {"--reasoning-budget-message"}, "MESSAGE",
        "message injected before the end-of-thinking tag when reasoning budget is exhausted (default: none)",
        [](common_params & params, const std::string & value) {
            params.sampling.reasoning_budget_message = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_THINK_BUDGET_MESSAGE"));
    add_opt(common_arg(
        {"--reasoning-preserve"},
        {"--no-reasoning-preserve"},
        "preserve reasoning trace in the full history, not just the last assistant message (default: enabled)\n"
        "compatible with certain templates having 'supports_preserve_reasoning' capability\n"
        "example: https://docs.z.ai/guides/capabilities/thinking-mode#preserved-thinking",
        [](common_params & params, bool value) {
            if (value) {
                params.default_template_kwargs["preserve_reasoning"] = "true";
            } else {
                params.default_template_kwargs["preserve_reasoning"] = "false";
            }
            params.preserve_reasoning_specified = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_REASONING_PRESERVE"));
    add_opt(common_arg(
        {"--chat-template"}, "JINJA_TEMPLATE",
        string_format(
            "set custom jinja chat template (default: template taken from model's metadata)\n"
            "if suffix/prefix are specified, template will be disabled\n"
            "only commonly used templates are accepted (unless --jinja is set before this flag):\n"
            "list of built-in templates:\n%s", list_builtin_chat_templates().c_str()
        ),
        [](common_params & params, const std::string & value) {
            params.chat_template = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_MTMD}).set_env("LLAMA_ARG_CHAT_TEMPLATE"));
    add_opt(common_arg(
        {"--chat-template-file"}, "JINJA_TEMPLATE_FILE",
        string_format(
            "set custom jinja chat template file (default: template taken from model's metadata)\n"
            "if suffix/prefix are specified, template will be disabled\n"
            "only commonly used templates are accepted (unless --jinja is set before this flag):\n"
            "list of built-in templates:\n%s", list_builtin_chat_templates().c_str()
        ),
        [](common_params & params, const std::string & value) {
            params.chat_template = read_file(value);
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CHAT_TEMPLATE_FILE"));
    add_opt(common_arg(
        {"--skip-chat-parsing"},
        {"--no-skip-chat-parsing"},
        string_format(
            "force a pure content parser, even if a Jinja template is specified; model will output everything "
            "in the content section, including any reasoning and/or tool calls (default: disabled)"
        ),
        [](common_params & params, bool value) {
            params.force_pure_content_parser = value;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SKIP_CHAT_PARSING"));
    add_opt(common_arg(
        {"--prefill-assistant"},
        {"--no-prefill-assistant"},
        string_format(
            "whether to prefill the assistant's response if the last message is an assistant message (default: prefill enabled)\n"
            "when this flag is set, if the last message is an assistant message then it will be treated as a full message and not prefilled\n"
        ),
        [](common_params & params, bool value) {
            params.prefill_assistant = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_PREFILL_ASSISTANT"));
    add_opt(common_arg(
        {"--chat-input-special"},
        {"--no-chat-input-special"},
        string_format("experimental: whether to parse special tokens from user input messages in chat completions, does not affect the raw /completions endpoint (default: %s)\n"
                      "note: this is not a security feature, do not rely on it to prevent prompt injection", params.chat_input_special ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.chat_input_special = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_CHAT_INPUT_SPECIAL"));
    add_opt(common_arg(
        {"--tool-grammar-lazy"},
        {"--no-tool-grammar-lazy"},
        string_format(
            "hand the Qwen3-Coder tool grammar to the sampler lazily: it waits for a tool-call start - the "
            "tool-call tag, or one of the tools' own <function=name> openers - before it masks anything, so prose "
            "before a call is sampled like an ungrammared reply and --spec-device-round can decide its rounds "
            "(default: %s)\n"
            "a forced call (tool_choice=required) and a response_format stay strict from the first token",
            params.tool_grammar_lazy ? "enabled" : "disabled"
        ),
        [](common_params & params, bool value) {
            params.tool_grammar_lazy = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TOOL_GRAMMAR_LAZY"));
    add_opt(common_arg(
        {"--tool-none-strip"},
        string_format(
            "[tool-none-strip] with tool_choice=none the tools stay in the prompt, so the model may still write a "
            "tool-call block; drop such blocks, whole or cut, from the reply's content instead of returning the "
            "markup as text (default: %s). DeepSeek V3.2/V4/V4.1 only",
            params.tool_none_strip ? "enabled" : "disabled"
        ),
        [](common_params & params) {
            params.tool_none_strip = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TOOL_NONE_STRIP"));
    add_opt(common_arg(
        {"--tool-none-reminder"},
        string_format(
            "with tool_choice=none, add a latest_reminder message after the last message that says tool calls are "
            "off for this reply. It renders after every kept prefix, so cached turns stay warm (default: %s). "
            "DeepSeek V4.1 templates with a latest_reminder role only",
            params.tool_none_reminder ? "enabled" : "disabled"
        ),
        [](common_params & params) {
            params.tool_none_reminder = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_TOOL_NONE_REMINDER"));
    add_opt(common_arg(
        {"-sps", "--slot-prompt-similarity"}, "SIMILARITY",
        string_format("how much the prompt of a request must match the prompt of a slot in order to use that slot (default: %.2f, 0.0 = disabled)\n", params.slot_prompt_similarity),
        [](common_params & params, const std::string & value) {
            params.slot_prompt_similarity = std::stof(value);
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--lora-init-without-apply"},
        string_format("load LoRA adapters without applying them (apply later via POST /lora-adapters) (default: %s)", params.lora_init_without_apply ? "enabled" : "disabled"),
        [](common_params & params) {
            params.lora_init_without_apply = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--sleep-idle-seconds"}, "SECONDS",
        string_format("number of seconds of idleness after which the server will sleep (default: %d; -1 = disabled)", params.sleep_idle_seconds),
        [](common_params & params, int value) {
            if (value == 0 || value < -1) {
                throw std::invalid_argument("invalid value: cannot be 0 or less than -1");
            }
            params.sleep_idle_seconds = value;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--sleep-on-ram-pressure"},
        "the idle sleep (--sleep-idle-seconds) only fires when the prompt cache holds 3/4 of --cache-ram or more,\n"
        "so it is a RAM drain and a quiet server keeps its model and conversations loaded (default: off - sleep on idle alone)",
        [](common_params & params) {
            params.sleep_on_ram_pressure = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--drain-mode"}, "MODE",
        string_format(
            "[drain] what SIGTERM does while requests run. 'off': stop now, the answers in flight are cut after the flush. "
            "'shadow' (default): the same stop, and one [drain-shadow] line per request saying what a drain would have done. "
            "'live': refuse new work (503, /health says draining) and let the requests already running finish, for at most "
            "--drain-ms, then flush and exit. A router's child always stops now: the router kills it after its own stop timeout (default: %s)",
            params.drain_mode == COMMON_DRAIN_OFF ? "off" : params.drain_mode == COMMON_DRAIN_LIVE ? "live" : "shadow"),
        [](common_params & params, const std::string & value) {
            if (value == "off") {
                params.drain_mode = COMMON_DRAIN_OFF;
            } else if (value == "shadow") {
                params.drain_mode = COMMON_DRAIN_SHADOW;
            } else if (value == "live") {
                params.drain_mode = COMMON_DRAIN_LIVE;
            } else {
                throw std::invalid_argument("error: --drain-mode must be 'off', 'shadow' or 'live'\n");
            }
        }
    ).set_env("LLAMA_ARG_DRAIN_MODE").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--drain-ms"}, "N",
        string_format(
            "[drain] how long --drain-mode live lets the running requests finish before they are cut and the cache is "
            "flushed, and the bound the shadow lines predict against. A service's stop timeout needs this plus the flush "
            "(default: %d)", params.drain_ms),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("--drain-ms must be >= 0");
            }
            params.drain_ms = value;
        }
    ).set_env("LLAMA_ARG_DRAIN_MS").set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--simple-io"},
        "use basic IO for better compatibility in subprocesses and limited consoles",
        [](common_params & params) {
            params.simple_io = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMPLETION, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--positive-file"}, "FNAME",
        string_format("positive prompts file, one prompt per line (default: '%s')", params.cvector_positive_file.c_str()),
        [](common_params & params, const std::string & value) {
            params.cvector_positive_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--negative-file"}, "FNAME",
        string_format("negative prompts file, one prompt per line (default: '%s')", params.cvector_negative_file.c_str()),
        [](common_params & params, const std::string & value) {
            params.cvector_negative_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--pca-batch"}, "N",
        string_format("batch size used for PCA. Larger batch runs faster, but uses more memory (default: %d)", params.n_pca_batch),
        [](common_params & params, int value) {
            params.n_pca_batch = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--pca-iter"}, "N",
        string_format("number of iterations used for PCA (default: %d)", params.n_pca_iterations),
        [](common_params & params, int value) {
            params.n_pca_iterations = value;
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--method"}, "{pca, mean}",
        "dimensionality reduction method to be used (default: pca)",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "pca") { params.cvector_dimre_method = DIMRE_METHOD_PCA; }
            else if (value == "mean") { params.cvector_dimre_method = DIMRE_METHOD_MEAN; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_CVECTOR_GENERATOR}));
    add_opt(common_arg(
        {"--output-format"}, "{md,jsonl}",
        "output format for batched-bench results (default: md)",
        [](common_params & params, const std::string & value) {
            /**/ if (value == "jsonl") { params.batched_bench_output_jsonl = true; }
            else if (value == "md") { params.batched_bench_output_jsonl = false; }
            else { throw std::invalid_argument("invalid value"); }
        }
    ).set_examples({LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"--log-disable"},
        "Log disable",
        [](common_params &) {
            common_log_pause(common_log_main());
        }
    ));
    add_opt(common_arg(
        {"--log-file"}, "FNAME",
        "Log to file",
        [](common_params &, const std::string & value) {
            common_log_set_file(common_log_main(), value.c_str());
        }
    ).set_env("LLAMA_ARG_LOG_FILE"));
    add_opt(common_arg(
        {"--log-jsonl"},
        {"--no-log-jsonl"},
        "Log as JSONL (one JSON object per line) to stdout, this also disables colored logging (default: disabled)",
        [](common_params &, bool value) {
            common_log_set_jsonl(value);
        }
    ).set_env("LLAMA_ARG_LOG_JSONL"));
    add_opt(common_arg(
        {"--log-prompts-dir"}, "PATH",
        "Log prompts to directory (auto-created if not present; only used for debugging, default: disabled)",
        [](common_params & params, const std::string & value) {
            params.path_prompts_log_dir = value;
            std::error_code ec;
            std::filesystem::create_directories(value, ec);
            if (ec) {
                fprintf(stderr, "warning: failed to create prompts-log-dir '%s': %s\n", value.c_str(), ec.message().c_str());
            }
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--log-colors"}, "[on|off|auto]",
        "Set colored logging ('on', 'off', or 'auto', default: 'auto')\n"
        "'auto' enables colors when output is to a terminal",
        [](common_params &, const std::string & value) {
            if (is_truthy(value)) {
                common_log_set_colors(common_log_main(), LOG_COLORS_ENABLED);
            } else if (is_falsey(value)) {
                common_log_set_colors(common_log_main(), LOG_COLORS_DISABLED);
            } else if (is_autoy(value)) {
                common_log_set_colors(common_log_main(), LOG_COLORS_AUTO);
            } else {
                throw std::invalid_argument(
                    string_format("error: unknown value for --log-colors: '%s'\n", value.c_str()));
            }
        }
    ).set_env("LLAMA_ARG_LOG_COLORS"));
    add_opt(common_arg(
        {"-v", "--verbose", "--log-verbose"},
        "Set verbosity level to infinity (i.e. log all messages, useful for debugging)",
        [](common_params & params) {
            params.verbosity = INT_MAX;
            common_log_set_verbosity_thold(INT_MAX);
        }
    ));
    add_opt(common_arg(
        {"--offline"},
        "Offline mode: forces use of cache, prevents network access",
        [](common_params & params) {
            params.offline = true;
        }
    ).set_examples({LLAMA_EXAMPLE_COMMON, LLAMA_EXAMPLE_DOWNLOAD, LLAMA_EXAMPLE_TOKENIZE}).set_env("LLAMA_ARG_OFFLINE"));
    add_opt(common_arg(
        {"-lv", "--verbosity", "--log-verbosity"}, "N",
        string_format("Set the verbosity threshold. Messages with a higher verbosity will be ignored. Values:\n"
            " - 0: generic output\n"
            " - 1: error\n"
            " - 2: warning\n"
            " - 3: info\n"
            " - 4: trace (more info)\n"
            " - 5: debug\n"
            "(default: %d)\n", params.verbosity),
        [](common_params & params, int value) {
            params.verbosity = value;
            common_log_set_verbosity_thold(value);
        }
    ).set_env("LLAMA_ARG_LOG_VERBOSITY"));
    add_opt(common_arg(
        {"--log-prefix"},
        {"--no-log-prefix"},
        "Enable prefix in log messages",
        [](common_params &, bool value) {
            common_log_set_prefix(common_log_main(), value);
        }
    ).set_env("LLAMA_ARG_LOG_PREFIX"));
    add_opt(common_arg(
        {"--log-timestamps"},
        {"--no-log-timestamps"},
        "Enable timestamps in log messages",
        [](common_params &, bool value) {
            common_log_set_timestamps(common_log_main(), value);
        }
    ).set_env("LLAMA_ARG_LOG_TIMESTAMPS"));

    //
    // speculative parameters
    //

    add_opt(common_arg(
        {"--spec-draft-hf", "-hfd", "-hfrd", "--hf-repo-draft"}, "<user>/<model>[:quant]",
        "Same as --hf-repo, but for the draft model (default: unused)",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.mparams.hf_repo = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_HF_REPO"));
    add_opt(common_arg(
        {"--spec-draft-threads", "-td", "--threads-draft"}, "N",
        "number of threads to use during generation (default: same as --threads)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams.n_threads = value;
            if (params.speculative.draft.cpuparams.n_threads <= 0) {
                params.speculative.draft.cpuparams.n_threads = std::thread::hardware_concurrency();
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-threads-batch", "-tbd", "--threads-batch-draft"}, "N",
        "number of threads to use during batch and prompt processing (default: same as --threads-draft)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams_batch.n_threads = value;
            if (params.speculative.draft.cpuparams_batch.n_threads <= 0) {
                params.speculative.draft.cpuparams_batch.n_threads = std::thread::hardware_concurrency();
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-mask", "-Cd", "--cpu-mask-draft"}, "M",
        "Draft model CPU affinity mask. Complements cpu-range-draft (default: same as --cpu-mask)",
        [](common_params & params, const std::string & mask) {
            params.speculative.draft.cpuparams.mask_valid = true;
            if (!parse_cpu_mask(mask, params.speculative.draft.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-range", "-Crd", "--cpu-range-draft"}, "lo-hi",
        "Ranges of CPUs for affinity. Complements --cpu-mask-draft",
        [](common_params & params, const std::string & range) {
            params.speculative.draft.cpuparams.mask_valid = true;
            if (!parse_cpu_range(range, params.speculative.draft.cpuparams.cpumask)) {
                throw std::invalid_argument("invalid range");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-strict", "--cpu-strict-draft"}, "<0|1>",
        "Use strict CPU placement for draft model (default: same as --cpu-strict)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams.strict_cpu = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-prio", "--prio-draft"}, "N",
        string_format("set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d)\n", params.speculative.draft.cpuparams.priority),
        [](common_params & params, int prio) {
            if (prio < 0 || prio > 3) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.cpuparams.priority = (enum ggml_sched_priority) prio;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-poll", "--poll-draft"}, "<0|1>",
        "Use polling to wait for draft model work (default: same as --poll)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams.poll = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-mask-batch", "-Cbd", "--cpu-mask-batch-draft"}, "M",
        "Draft model CPU affinity mask. Complements cpu-range-draft (default: same as --cpu-mask)",
        [](common_params & params, const std::string & mask) {
            params.speculative.draft.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_mask(mask, params.speculative.draft.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-range-batch", "-Crbd", "--cpu-range-batch-draft"}, "lo-hi",
        "Ranges of CPUs for affinity. Complements --cpu-mask-draft-batch)",
        [](common_params & params, const std::string & range) {
            params.speculative.draft.cpuparams_batch.mask_valid = true;
            if (!parse_cpu_range(range, params.speculative.draft.cpuparams_batch.cpumask)) {
                throw std::invalid_argument("invalid cpumask");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE}));
    add_opt(common_arg(
        {"--spec-draft-cpu-strict-batch", "--cpu-strict-batch-draft"}, "<0|1>",
        "Use strict CPU placement for draft model (default: --cpu-strict-draft)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams_batch.strict_cpu = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-prio-batch", "--prio-batch-draft"}, "N",
        string_format("set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime (default: %d)\n", params.speculative.draft.cpuparams_batch.priority),
        [](common_params & params, int prio) {
            if (prio < 0 || prio > 3) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.cpuparams_batch.priority = (enum ggml_sched_priority) prio;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-poll-batch", "--poll-batch-draft"}, "<0|1>",
        "Use polling to wait for draft model work (default: --poll-draft)",
        [](common_params & params, int value) {
            params.speculative.draft.cpuparams_batch.poll = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"}, "TYPE",
        string_format(
            "KV cache data type for K for the draft model\n"
            "allowed values: %s\n"
            "(default: %s)",
            get_all_kv_cache_types().c_str(),
            ggml_type_name(params.speculative.draft.cache_type_k)
        ),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.cache_type_k = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"));
    add_opt(common_arg(
        {"--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"}, "TYPE",
        string_format(
            "KV cache data type for V for the draft model\n"
            "allowed values: %s\n"
            "(default: %s)",
            get_all_kv_cache_types().c_str(),
            ggml_type_name(params.speculative.draft.cache_type_v)
        ),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.cache_type_v = kv_cache_type_from_str(value);
        }
    ).set_env("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"));
    add_opt(common_arg(
        {"--spec-draft-override-tensor", "-otd", "--override-tensor-draft"}, "<tensor name pattern>=<buffer type>,...",
        "override tensor buffer type for draft model", [](common_params & params, const std::string & value) {
            parse_tensor_buffer_overrides(value, params.speculative.draft.tensor_buft_overrides);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-draft-cpu-moe", "-cmoed", "--cpu-moe-draft"},
        "keep all Mixture of Experts (MoE) weights in the CPU for the draft model",
        [](common_params & params) {
            params.speculative.draft.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_CPU_MOE"));
    add_opt(common_arg(
        {"--spec-draft-n-cpu-moe", "--spec-draft-ncmoe", "-ncmoed", "--n-cpu-moe-draft"}, "N",
        "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU for the draft model",
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            llm_add_n_cpu_ffn_overrides(value, LLM_FFN_EXPS_REGEX, params.speculative.draft.tensor_buft_overrides);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE"));

    add_opt(common_arg(
        {"--spec-draft-n-max"}, "N",
        string_format("number of tokens to draft for speculative decoding (default: %d)", params.speculative.draft.n_max),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.n_max = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_MAX"));
    add_opt(common_arg(
        {"--spec-draft-n-min"}, "N",
        string_format("minimum number of draft tokens to use for speculative decoding (default: %d)", params.speculative.draft.n_min),
        [](common_params & params, int value) {
            params.speculative.draft.n_min = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_MIN"));
    add_opt(common_arg(
        {"--spec-adaptive-n-max"},
        {"--no-spec-adaptive-n-max"},
        string_format("[spec] shorten a sequence's draft length from its own recent acceptance (default: %s). "
            "A window of 64 drafted tokens under 0.25 accepted drafts half the length, then to 1; a window at or "
            "above 0.50 restores it. A sequence whose draft stopped tracking the target then costs one small draft "
            "per token instead of the full block, until its acceptance recovers (the MTP and draft-simple drafts "
            "honor the cap)",
            params.speculative.draft.adaptive_n_max ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.speculative.draft.adaptive_n_max = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_ADAPTIVE_N_MAX"));
    add_opt(common_arg(
        {"--spec-device-round"},
        {"--no-spec-device-round"},
        string_format("[spec] keep the round's verdict on the device (default: %s). The target samples every verify "
            "row on the backend and the accept decision is read from those picks, so no vocab of logits per row "
            "crosses to the host. A row the backend did not sample - a grammar, pre-sampling logprobs, a chain it "
            "cannot build - is verified on the host as today",
            params.speculative.device_round ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.speculative.device_round = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_DEVICE_ROUND"));
    add_opt(common_arg(
        {"--spec-device-round-lazy"},
        {"--no-spec-device-round-lazy"},
        string_format("[spec] let --spec-device-round decide rounds for requests carrying a lazy grammar or a "
            "reasoning budget (default: %s). While the grammar has not seen its trigger and the budget is not "
            "forcing, nothing masks and the device still decides; the round stops at the row whose acceptance "
            "turns a mask on and the host path runs as today from there. A non-lazy grammar (forced tool call, "
            "response_format) and an llguidance grammar stay on the host",
            params.speculative.device_round_lazy ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.speculative.device_round_lazy = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_DEVICE_ROUND_LAZY"));
    add_opt(common_arg(
        {"--spec-group-rows"}, "N",
        string_format("[spec] the most verify rows the generating sequences put in one round together, 0 = off (default: %d). "
            "Each of k generating sequences drafts at most N/k - 1 tokens, the remainder going to the first ones. "
            "A MoE verify reads the experts of every row, and past 8 rows the matvec gives way to a matmul that costs "
            "as much at 12 rows as at 16", params.speculative.draft.group_rows),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.group_rows = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_GROUP_ROWS"));
    add_opt(common_arg(
        {"--spec-group-depth"},
        string_format("[spec] every generating sequence drafts the same depth, 0 to --spec-draft-n-max, chosen each round "
            "for the most expected tokens per ms of the group's round (default: %s). Equal depths keep the verify in "
            "one ubatch; depth 0 skips the draft pass when the group's acceptance does not pay for the rows. Round "
            "ms by streams and depth: LLAMA_SPEC_GROUP_MS=\"k1d0,k1d1,..;k2d0,..\" (default: measured on deepseek41)",
            params.speculative.draft.group_depth ? "enabled" : "disabled"),
        [](common_params & params) {
            params.speculative.draft.group_depth = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_GROUP_DEPTH"));
    add_opt(common_arg(
        {"--spec-cost-depth"}, "N",
        string_format("[spec] choose each round's draft depth by measured tokens per ms over 1..min(N, --spec-draft-n-max), "
            "0 = off (default: %d). A per-round cost table is filled from the measured draft and verify time of each "
            "round, keyed by the group's verify width and the KV depth, and each seat takes the depth with the best "
            "expected accepted tokens per marginal ms - so concurrent streams are priced as the group they are. The "
            "state rows are allocated for the deepest round at boot, so the depth never resizes them",
            params.speculative.draft.cost_depth_max),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.cost_depth_max = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COST_DEPTH"));
    add_opt(common_arg(
        {"--spec-draft-n-ubatch"}, "N",
        string_format("physical maximum batch size of the draft context, use a smaller value to spare VRAM (default: %d - same as --n-ubatch)", params.speculative.draft.n_ubatch),
        [](common_params & params, int value) {
            if (value < 0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.draft.n_ubatch = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_N_UBATCH"));
    add_opt(common_arg(
        {"--spec-synth-len"}, "L",
        "target mean synthetic acceptance length, including the target token (benchmarking only)",
        [](common_params & params, const std::string & value) {
            const std::string text = string_strip(value);
            size_t pos = 0;
            const double length = std::stod(text, &pos);
            if (pos != text.size() || length == -1.0) {
                throw std::invalid_argument("invalid value");
            }
            params.speculative.synth_len = length;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_SYNTH_LEN"));
    add_opt(common_arg(
        {"--spec-synth-rates"}, "P0,P1,...",
        "comma-separated unconditional per-position synthetic acceptance probabilities (benchmarking only)",
        [](common_params & params, const std::string & value) {
            const auto values = string_split<std::string>(value, ',');
            std::vector<double> rates;
            rates.reserve(values.size());
            for (const auto & raw : values) {
                const std::string text = string_strip(raw);
                size_t pos = 0;
                const double rate = std::stod(text, &pos);
                if (pos != text.size()) {
                    throw std::invalid_argument("invalid value");
                }
                rates.push_back(rate);
            }
            params.speculative.synth_rates = std::move(rates);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_SYNTH_RATES"));

    add_opt(common_arg(
        {"--spec-draft-p-split", "--draft-p-split"}, "P",
        string_format("speculative decoding split probability (default: %.2f)", (double)params.speculative.draft.p_split),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.p_split = std::stof(value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_P_SPLIT"));
    add_opt(common_arg(
        {"--spec-draft-p-min", "--draft-p-min"}, "P",
        string_format("minimum speculative decoding probability (greedy) (default: %.2f)", (double)params.speculative.draft.p_min),
        [](common_params & params, const std::string & value) {
            params.speculative.draft.p_min = std::stof(value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_P_MIN"));
    add_opt(common_arg(
        {"--spec-draft-backend-sampling"},
        {"--no-spec-draft-backend-sampling"},
        string_format("offload draft sampling to the backend (default: %s)",
                      params.speculative.draft.backend_sampling ? "enabled" : "disabled"),
        [](common_params & params, bool value) {
            params.speculative.draft.backend_sampling = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_BACKEND_SAMPLING"));
    add_opt(common_arg(
        {"--spec-draft-sampling"}, "{greedy,probabilistic}",
        string_format("how the draft is sampled: greedy takes its argmax, probabilistic samples it and has "
                      "the target verify by rejection sampling (default: %s)",
                      params.speculative.draft.probabilistic ? "probabilistic" : "greedy"),
        [](common_params & params, const std::string & value) {
            if (value == "greedy") {
                params.speculative.draft.probabilistic = false;
            } else if (value == "probabilistic") {
                params.speculative.draft.probabilistic = true;
            } else {
                throw std::invalid_argument("invalid value, must be one of: greedy, probabilistic");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_DRAFT_SAMPLING"));
    add_opt(common_arg(
        {"--spec-draft-device", "-devd", "--device-draft"}, "<dev1,dev2,..>",
        "comma-separated list of devices to use for offloading the draft model (none = don't offload, default: follows --device)\n"
        "use --list-devices to see a list of available devices",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.devices = parse_device_list(value);
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    GGML_ASSERT(params.speculative.draft.n_gpu_layers < 0); // string_format would need to be extended for a default >= 0
    add_opt(common_arg(
        {"--spec-draft-ngl", "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft"}, "N",
        string_format("max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: %s)",
            params.speculative.draft.n_gpu_layers == -1 ? "auto" : "all"),
        [](common_params & params, const std::string & value) {
            if (value == "auto") {
                params.speculative.draft.n_gpu_layers = -1;
            } else if (value == "all") {
                params.speculative.draft.n_gpu_layers = -2;
            } else {
                params.speculative.draft.n_gpu_layers = std::stoi(value);
            }
            if (!llama_supports_gpu_offload()) {
                fprintf(stderr, "warning: no usable GPU found, --gpu-layers-draft option will be ignored\n");
                fprintf(stderr, "warning: one possible reason is that llama.cpp was compiled without GPU support\n");
                fprintf(stderr, "warning: consult docs/build.md for compilation instructions\n");
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_N_GPU_LAYERS_DRAFT"));
    add_opt(common_arg(
        {"--spec-draft-model", "-md", "--model-draft"}, "FNAME",
        "draft model for speculative decoding (default: unused)",
        [](common_params & params, const std::string & value) {
            params.speculative.draft.mparams.path = value;
            params.speculative.draft.mparams.hf_file = value; // will be used if --spec-draft-hf is set
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI, LLAMA_EXAMPLE_IMATRIX}).set_env("LLAMA_ARG_SPEC_DRAFT_MODEL"));
    add_opt(common_arg(
        {"--spec-type"}, common_speculative_all_types_str(),
        string_format("comma-separated list of types of speculative decoding to use (default: %s)\n",
            common_speculative_type_name_str(params.speculative.types).c_str()),
        [](common_params & params, const std::string & value) {
            const auto types_str = string_split<std::string>(value, ',');
            auto types = common_speculative_types_from_names(types_str);
            params.speculative.types.insert(params.speculative.types.end(), types.begin(), types.end());
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_SPEC_TYPE"));
    add_opt(common_arg(
        {"--spec-copy"},
        "[spec-copy] draft by copying ahead of the other drafters: the request's OpenAI `prediction`, and with "
        "--spec-copy-prompt also the prompt and the reply. A sequence that generates alone may verify up to "
        "--spec-copy-n-max tokens (default: disabled)",
        [](common_params & params) {
            auto & t = params.speculative.types;
            t.erase(std::remove(t.begin(), t.end(), COMMON_SPECULATIVE_TYPE_NONE), t.end());
            if (std::find(t.begin(), t.end(), COMMON_SPECULATIVE_TYPE_COPY) == t.end()) {
                t.push_back(COMMON_SPECULATIVE_TYPE_COPY);
            }
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COPY"));
    add_opt(common_arg(
        {"--spec-copy-n-max"}, "N",
        string_format("[spec-copy] longest copy draft (default: %d)", params.speculative.copy.n_max),
        [](common_params & params, int value) {
            if (value < 1 || value > 128) {
                throw std::invalid_argument("--spec-copy-n-max must be between 1 and 128");
            }
            params.speculative.copy.n_max = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COPY_N_MAX"));
    add_opt(common_arg(
        {"--spec-copy-min-match"}, "N",
        string_format("[spec-copy] tokens a prompt or reply match must share with the tail (default: %d)", params.speculative.copy.min_match),
        [](common_params & params, int value) {
            if (value < 3 || value > 64) {
                throw std::invalid_argument("--spec-copy-min-match must be between 3 and 64");
            }
            params.speculative.copy.min_match = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COPY_MIN_MATCH"));
    add_opt(common_arg(
        {"--spec-copy-prompt"},
        "[spec-copy] also copy from the prompt and the reply, not only from a prediction (default: disabled)",
        [](common_params & params) {
            params.speculative.copy.from_prompt = true;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}).set_env("LLAMA_ARG_SPEC_COPY_PROMPT"));
    add_opt(common_arg(
        {"--spec-ngram-mod-n-min"}, "N",
        string_format("minimum number of ngram tokens to use for ngram-based speculative decoding (default: %d)", params.speculative.ngram_mod.n_min),
        [](common_params & params, int value) {
            if (value < 0 || value > 1024) {
                throw std::invalid_argument("ngram n-min must be between 0 and 1024 inclusive");
            }
            params.speculative.ngram_mod.n_min = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-mod-n-max"}, "N",
        string_format("maximum number of ngram tokens to use for ngram-based speculative decoding (default: %d)", params.speculative.ngram_mod.n_max),
        [](common_params & params, int value) {
            if (value < 0 || value > 1024) {
                throw std::invalid_argument("ngram n-max must be between 0 and 1024 inclusive");
            }
            params.speculative.ngram_mod.n_max = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-mod-n-match"}, "N",
        string_format("ngram-mod lookup length (default: %d)", params.speculative.ngram_mod.n_match),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_mod.n_match = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-ngram-simple-size-n"}, "N",
        string_format("ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: %d)", params.speculative.ngram_simple.size_n),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_simple.size_n = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-simple-size-m"}, "N",
        string_format("ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: %d)", params.speculative.ngram_simple.size_m),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size M must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_simple.size_m = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-simple-min-hits"}, "N",
        string_format("minimum hits for ngram-simple speculative decoding (default: %d)", params.speculative.ngram_simple.min_hits),
        [](common_params & params, int value) {
            if (value < 1) {
                throw std::invalid_argument("ngram min hits must be at least 1");
            }
            params.speculative.ngram_simple.min_hits = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-ngram-map-k-size-n"}, "N",
        string_format("ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: %d)", params.speculative.ngram_map_k.size_n),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k.size_n = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k-size-m"}, "N",
        string_format("ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: %d)", params.speculative.ngram_map_k.size_m),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size M must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k.size_m = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k-min-hits"}, "N",
        string_format("minimum hits for ngram-map-k speculative decoding (default: %d)", params.speculative.ngram_map_k.min_hits),
        [](common_params & params, int value) {
            if (value < 1) {
                throw std::invalid_argument("ngram min hits must be at least 1");
            }
            params.speculative.ngram_map_k.min_hits = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-ngram-map-k4v-size-n"}, "N",
        string_format("ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: %d)", params.speculative.ngram_map_k4v.size_n),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size N must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k4v.size_n = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k4v-size-m"}, "N",
        string_format("ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: %d)", params.speculative.ngram_map_k4v.size_m),
        [](common_params & params, int value) {
            if (value < 1 || value > 1024) {
                throw std::invalid_argument("ngram size M must be between 1 and 1024 inclusive");
            }
            params.speculative.ngram_map_k4v.size_m = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));
    add_opt(common_arg(
        {"--spec-ngram-map-k4v-min-hits"}, "N",
        string_format("minimum hits for ngram-map-k4v speculative decoding (default: %d)", params.speculative.ngram_map_k4v.min_hits),
        [](common_params & params, int value) {
            if (value < 1) {
                throw std::invalid_argument("ngram min hits must be at least 1");
            }
            params.speculative.ngram_map_k4v.min_hits = value;
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    //
    // removed params
    //

    add_opt(common_arg(
        {"--draft", "--draft-n", "--draft-max"}, "N",
        "the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use --spec-draft-n-max or --spec-ngram-mod-n-max");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_DRAFT_MAX"));
    add_opt(common_arg(
        {"--draft-min", "--draft-n-min"}, "N",
        "the argument has been removed. use --spec-draft-n-min or --spec-ngram-mod-n-min",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use --spec-draft-n-min or --spec-ngram-mod-n-min");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SPECULATIVE, LLAMA_EXAMPLE_LOOKUP, LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}).set_env("LLAMA_ARG_DRAFT_MIN"));
    add_opt(common_arg(
        {"--spec-ngram-size-n"}, "N",
        "the argument has been removed. use the respective --spec-ngram-*-size-n or --spec-ngram-mod-n-match",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use the respective --spec-ngram-*-size-n");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--spec-ngram-size-m"}, "N",
        "the argument has been removed. use the respective --spec-ngram-*-size-m",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use the respective --spec-ngram-*-size-m");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--spec-ngram-min-hits"}, "N",
        "the argument has been removed. use the respective --spec-ngram-*-min-hits",
        [](common_params & /*params*/, int /*value*/) {
            arg_removed("use the respective --spec-ngram-*-min-hits");
        }
    ).set_spec().set_examples({LLAMA_EXAMPLE_SERVER}));

    //
    // TTS params
    //

    add_opt(common_arg(
        {"--tts-lang"}, "FNAME",
        "language (ISO 639-1) for audio generation\n"
        "see docs/multimodal/tts.md for per-model usage notes",
        [](common_params & params, const std::string & value) {
            params.tts_lang = value;
        }
    ).set_examples({LLAMA_EXAMPLE_TTS, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--tts-voice"}, "VOICE",
        "voice for audio generation (model-dependent)\n"
        "see docs/multimodal/tts.md for per-model usage notes",
        [](common_params & params, const std::string & value) {
            params.tts_voice = value;
        }
    ).set_examples({LLAMA_EXAMPLE_TTS, LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--tts-speaker-file"}, "FNAME",
        "speaker file path for audio generation",
        [](common_params & params, const std::string & value) {
            params.tts_speaker_file = value;
        }
    ).set_examples({LLAMA_EXAMPLE_TTS}));
    add_opt(common_arg(
        {"--tts-speaker-text"}, "TEXT",
        "transcript of --tts-speaker-file, for models that need it to clone the voice\n"
        "see docs/multimodal/tts.md for per-model usage notes",
        [](common_params & params, const std::string & value) {
            params.tts_speaker_text = value;
        }
    ).set_examples({LLAMA_EXAMPLE_TTS}));

    //
    // diffusion params
    //

    add_opt(common_arg(
        {"--diffusion-steps"}, "N",
        string_format("number of diffusion steps (default: %d)", params.diffusion.steps),
        [](common_params & params, int value) { params.diffusion.steps = value; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-visual"},
        string_format("enable visual diffusion mode (show progressive generation) (default: %s)", params.diffusion.visual_mode ? "true" : "false"),
        [](common_params & params) { params.diffusion.visual_mode = true; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-eps"}, "F",
        string_format("epsilon for timesteps (default: %.6f)", (double) params.diffusion.eps),
        [](common_params & params, const std::string & value) { params.diffusion.eps = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-algorithm"}, "N",
        string_format(
            "diffusion algorithm: 0=DIFFUSION_ALGORITHM_ORIGIN, 1=DIFFUSION_ALGORITHM_ENTROPY_BASED, "
            "2=DIFFUSION_ALGORITHM_MARGIN_BASED, 3=DIFFUSION_ALGORITHM_RANDOM, "
            "4=DIFFUSION_ALGORITHM_CONFIDENCE_BASED (default: %d)", params.diffusion.algorithm),
        [](common_params & params, int value) { params.diffusion.algorithm = value; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-alg-temp"}, "F",
        string_format("dream algorithm temperature (default: %.3f)", (double) params.diffusion.alg_temp),
        [](common_params & params, const std::string & value) { params.diffusion.alg_temp = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-block-length"}, "N",
        string_format("llada block length for generation (default: %d)", params.diffusion.block_length),
        [](common_params & params, int value) { params.diffusion.block_length = value; }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-cfg-scale"}, "F",
        string_format("llada classifier-free guidance scale (default: %.3f)", (double) params.diffusion.cfg_scale),
        [](common_params & params, const std::string & value) { params.diffusion.cfg_scale = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        {"--diffusion-add-gumbel-noise"}, "F",
        string_format("add gumbel noise to the logits if temp > 0.0 (default: %s)", params.diffusion.add_gumbel_noise ? "true" : "false"),
        [](common_params & params, const std::string & value) { params.diffusion.add_gumbel_noise = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_DIFFUSION }));
    add_opt(common_arg(
        { "-lr", "--learning-rate" }, "ALPHA",
        string_format("adamw or sgd optimizer alpha (default: %.2g); note: sgd alpha recommended ~10x (no momentum)", (double) params.lr.lr0),
        [](common_params & params, const std::string & value) { params.lr.lr0 = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg({ "-lr-min", "--learning-rate-min" }, "ALPHA",
        string_format("(if >0) final learning rate after decay (if -decay-epochs is set, default=%.2g)",
            (double) params.lr.lr_min),
        [](common_params & params, const std::string & value) { params.lr.lr_min = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-decay-epochs", "--learning-rate-decay-epochs"}, "ALPHA",
        string_format("(if >0) decay learning rate to -lr-min after this many epochs (exponential decay, default=%.2g)", (double) params.lr.decay_epochs),
        [](common_params & params, const std::string & value) { params.lr.decay_epochs = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-wd", "--weight-decay"}, "WD",
        string_format("adamw or sgd optimizer weight decay (0 is off; recommend very small e.g. 1e-9) (default: %.2g).", (double) params.lr.wd),
        [](common_params & params, const std::string & value) { params.lr.wd = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-val-split", "--val-split"}, "FRACTION",
        string_format("fraction of data to use as validation set for training (default: %.2g).", (double) params.val_split),
        [](common_params & params, const std::string & value) { params.val_split = std::stof(value); }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-epochs", "--epochs"}, "N",
        string_format("optimizer max # of epochs (default: %d)", params.lr.epochs),
        [](common_params & params, int epochs) { params.lr.epochs = epochs; }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"-opt", "--optimizer"}, "sgd|adamw", "adamw or sgd",
        [](common_params & params, const std::string & name) {
            params.optimizer = common_opt_get_optimizer(name.c_str());
            if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_COUNT) {
                throw std::invalid_argument("invalid --optimizer, valid options: adamw, sgd");
            }
        }
    ).set_examples({ LLAMA_EXAMPLE_FINETUNE }));
    add_opt(common_arg(
        {"--check"},
        string_format("check rather than generate results (default: %s)", params.check ? "true" : "false"),
        [](common_params & params) {
            params.check = true;
        }
    ).set_examples({LLAMA_EXAMPLE_RESULTS}));
    add_opt(common_arg(
        {"--save-logits"},
        string_format("save final logits to files for verification (default: %s)", params.save_logits ? "true" : "false"),
        [](common_params & params) {
            params.save_logits = true;
        }
    ).set_examples({LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--logits-output-dir"}, "PATH",
        string_format("directory for saving logits output files (default: %s)", params.logits_output_dir.c_str()),
        [](common_params & params, const std::string & value) {
            params.logits_output_dir = value;
        }
    ).set_examples({LLAMA_EXAMPLE_DEBUG}));
    add_opt(common_arg(
        {"--tensor-filter"}, "REGEX",
        "filter tensor names for debug output (regex pattern, can be specified multiple times)",
        [](common_params & params, const std::string & value) {
            params.tensor_filter.push_back(value);
        }
    ).set_examples({LLAMA_EXAMPLE_DEBUG}));

    // presets

    add_opt(common_arg(
        {"--embd-gemma-default"},
        string_format("use default EmbeddingGemma model (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/embeddinggemma-300M-qat-q4_0-GGUF";
            params.model.hf_file = "embeddinggemma-300M-qat-Q4_0.gguf";
            params.port = 8011;
            params.n_ubatch = 2048;
            params.n_batch = 2048;
            params.n_parallel = 32;
            params.n_ctx = 2048*params.n_parallel;
            params.verbose_prompt = true;
            params.embedding = true;
        }
    ).set_examples({LLAMA_EXAMPLE_EMBEDDING, LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-1.5b-default"},
        string_format("use default Qwen 2.5 Coder 1.5B (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-1.5B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-1.5b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-3b-default"},
        string_format("use default Qwen 2.5 Coder 3B (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-3B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-3b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-7b-default"},
        string_format("use default Qwen 2.5 Coder 7B (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-7b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-7b-spec"},
        string_format("use Qwen 2.5 Coder 7B + 0.5B draft for speculative decoding (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-7b-q8_0.gguf";
            params.speculative.draft.mparams.hf_repo = "ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF";
            params.speculative.draft.mparams.hf_file = "qwen2.5-coder-0.5b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-14b-spec"},
        string_format("use Qwen 2.5 Coder 14B + 0.5B draft for speculative decoding (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen2.5-Coder-14B-Q8_0-GGUF";
            params.model.hf_file = "qwen2.5-coder-14b-q8_0.gguf";
            params.speculative.draft.mparams.hf_repo = "ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF";
            params.speculative.draft.mparams.hf_file = "qwen2.5-coder-0.5b-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--fim-qwen-30b-default"},
        string_format("use default Qwen 3 Coder 30B A3B Instruct (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/Qwen3-Coder-30B-A3B-Instruct-Q8_0-GGUF";
            params.model.hf_file = "qwen3-coder-30b-a3b-instruct-q8_0.gguf";
            params.port = 8012;
            params.n_ubatch = 1024;
            params.n_batch = 1024;
            params.n_ctx = 0;
            params.n_cache_reuse = 256;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));

    add_opt(common_arg(
        {"--gpt-oss-20b-default"},
        string_format("use gpt-oss-20b (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gpt-oss-20b-GGUF";
            params.model.hf_file = "gpt-oss-20b-mxfp4.gguf";
            params.port = 8013;
            params.n_ubatch = 2048;
            params.n_batch = 32768;
            params.n_parallel = 2;
            params.n_ctx = 131072*params.n_parallel;
            params.sampling.temp = 1.0f;
            params.sampling.top_p = 1.0f;
            params.sampling.top_k = 0;
            params.sampling.min_p = 0.01f;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--gpt-oss-120b-default"},
        string_format("use gpt-oss-120b (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gpt-oss-120b-GGUF";
            params.port = 8013;
            params.n_ubatch = 2048;
            params.n_batch = 32768;
            params.n_parallel = 2;
            params.n_ctx = 131072*params.n_parallel;
            params.sampling.temp = 1.0f;
            params.sampling.top_p = 1.0f;
            params.sampling.top_k = 0;
            params.sampling.min_p = 0.01f;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--vision-gemma-4b-default"},
        string_format("use Gemma 3 4B QAT (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gemma-3-4b-it-qat-GGUF";
            params.port = 8014;
            params.n_ctx = 0;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--vision-gemma-12b-default"},
        string_format("use Gemma 3 12B QAT (note: can download weights from the internet)"),
        [](common_params & params) {
            params.model.hf_repo = "ggml-org/gemma-3-12b-it-qat-GGUF";
            params.port = 8014;
            params.n_ctx = 0;
            params.use_jinja = true;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    add_opt(common_arg(
        {"--spec-default"},
        string_format("enable default speculative decoding config"),
        [](common_params & params) {
            params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
            params.speculative.ngram_mod.n_match = 24;
            params.speculative.ngram_mod.n_min = 48;
            params.speculative.ngram_mod.n_max = 64;

            // TODO: not sure if this is a good config - explore more settings and potentially enable it
            //params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
            //params.speculative.ngram_map_k4v.size_n = 8;
            //params.speculative.ngram_map_k4v.size_m = 24;
            //params.speculative.ngram_map_k4v.min_hits = 2;
        }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_CLI}));

    return ctx_arg;
}

void common_params_add_preset_options(std::vector<common_arg> & args) {
    // arguments below won't be treated as CLI args, only preset options
    args.push_back(common_arg(
        {"load-on-startup"}, "NAME",
        "in server router mode, autoload this model on startup",
        [](common_params &, const std::string &) { /* unused */ }
    ).set_env(COMMON_ARG_PRESET_LOAD_ON_STARTUP).set_preset_only());

    args.push_back(common_arg(
        {"stop-timeout"}, "SECONDS",
        "in server router mode, force-kill model instance after this many seconds of graceful shutdown",
        [](common_params &, int) { /* unused */ }
    ).set_env(COMMON_ARG_PRESET_STOP_TIMEOUT).set_preset_only());

    args.push_back(common_arg(
        {"dedup-cache-models"}, "0|1",
        "in server router mode, hide a cached model from the model list when this preset resolves to the same model file",
        [](common_params &, const std::string &) { /* unused */ }
    ).set_env(COMMON_ARG_PRESET_DEDUP_CACHE_MODELS).set_preset_only());

    // args.push_back(common_arg(
    //     {"pin"},
    //     "in server router mode, do not unload this model if models_max is exceeded",
    //     [](common_params &) { /* unused */ }
    // ).set_preset_only());
}

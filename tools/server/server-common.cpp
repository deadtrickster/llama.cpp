#include "arg.h"
#include "common.h"
#include "download.h"
#include "log.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "chat.h"
#include "base64.hpp"
#include "hash/hash.h"
#include "hash/xxhash/xxhash.h"

#include "server-common.h"
#include "server-embd.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <set>
#include <sstream>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>
#include <cstring>
#include <type_traits>
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

#ifdef _WIN32
// windows.h defines min and max as macros, which breaks std::min and std::max
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#include <mach-o/dyld.h>
#include <limits.h>
#else
#include <unistd.h>
#endif

std::filesystem::path get_server_exec_path() {
#if defined(_WIN32)
    wchar_t buf[32768] = { 0 };  // Large buffer to handle long paths
    DWORD len = GetModuleFileNameW(nullptr, buf, _countof(buf));
    if (len == 0 || len >= _countof(buf)) {
        throw std::runtime_error("GetModuleFileNameW failed or path too long");
    }
    return std::filesystem::path(buf);
#elif defined(__APPLE__) && defined(__MACH__)
    char small_path[PATH_MAX];
    uint32_t size = sizeof(small_path);

    if (_NSGetExecutablePath(small_path, &size) == 0) {
        // resolve any symlinks to get absolute path
        try {
            return std::filesystem::canonical(std::filesystem::path(small_path));
        } catch (...) {
            return std::filesystem::path(small_path);
        }
    } else {
        // buffer was too small, allocate required size and call again
        std::vector<char> buf(size);
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            try {
                return std::filesystem::canonical(std::filesystem::path(buf.data()));
            } catch (...) {
                return std::filesystem::path(buf.data());
            }
        }
        throw std::runtime_error("_NSGetExecutablePath failed after buffer resize");
    }
#else
    char path[FILENAME_MAX];
    ssize_t count = readlink("/proc/self/exe", path, FILENAME_MAX);
    if (count <= 0) {
        throw std::runtime_error("failed to resolve /proc/self/exe");
    }
    return std::filesystem::path(std::string(path, count));
#endif
}

json format_error_response(const std::string & message, const enum error_type type) {
    std::string type_str;
    int code = 500;
    switch (type) {
        case ERROR_TYPE_INVALID_REQUEST:
            type_str = "invalid_request_error";
            code = 400;
            break;
        case ERROR_TYPE_AUTHENTICATION:
            type_str = "authentication_error";
            code = 401;
            break;
        case ERROR_TYPE_NOT_FOUND:
            type_str = "not_found_error";
            code = 404;
            break;
        case ERROR_TYPE_SERVER:
            type_str = "server_error";
            code = 500;
            break;
        case ERROR_TYPE_PERMISSION:
            type_str = "permission_error";
            code = 403;
            break;
        case ERROR_TYPE_NOT_SUPPORTED:
            type_str = "not_supported_error";
            code = 501;
            break;
        case ERROR_TYPE_UNAVAILABLE:
            type_str = "unavailable_error";
            code = 503;
            break;
        case ERROR_TYPE_EXCEED_CONTEXT_SIZE:
            type_str = "exceed_context_size_error";
            code = 400;
            break;
        case ERROR_TYPE_DELTA_RESEND:
            // [delta-media] the same answer a delta miss gives before the task is posted: the client resends the
            // whole conversation, which carries the media bytes and can be prefilled
            return json {
                {"code",    "resend_full"},
                {"type",    "delta_miss"},
                {"reason",  "no_restore"},
                {"message", message},
            };
    }
    return json {
        {"code", code},
        {"message", message},
        {"type", type_str},
    };
}

//
// server_slot_stats
//

json server_slot_stats::to_json() const {
    json base = {
        {"cache_n",                n_prompt_cached},

        {"prompt_n",               n_prompt_processed},
        {"prompt_ms",              t_prompt_ms()},
        {"prompt_per_token_ms",    t_prompt_per_token_ms()},
        {"prompt_per_second",      n_prompt_tps()},

        {"predicted_n",            n_gen},
        {"predicted_ms",           t_gen_ms()},
        {"predicted_per_token_ms", t_gen_per_token_ms()},
        {"predicted_per_second",   n_gen_tps()},
        {"queued_ms",              t_queued_us / 1000.0},
        {"gate_ms",                t_gate_us / 1000.0},
    };

    if (n_draft_tokens > 0) {
        base["draft_n"]          = n_draft_tokens;
        base["draft_n_accepted"] = n_draft_accepted;
    }

    return base;
}

//
// random string / id
//

std::string random_string() {
    static const std::string str("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");

    std::random_device rd;
    std::mt19937 generator(rd());

    std::string result(32, ' ');

    for (int i = 0; i < 32; ++i) {
        result[i] = str[generator() % str.size()];
    }

    return result;
}

std::string gen_chatcmplid() {
    return "chatcmpl-" + random_string();
}

std::string gen_tool_call_id() {
    return random_string();
}

std::string get_media_marker(bool use_global) {
    if (!use_global) {
        return std::string("<__media_") + random_string() + "__>";
    }
    static const std::string marker = []() {
        // allow user to pin a reproducible marker via env var
        const char * env = getenv("LLAMA_MEDIA_MARKER");
        if (env && env[0] != '\0') {
            return std::string(env);
        }
        return get_media_marker(false);
    }();
    return marker;
}

//
// audio utils
//

std::string pcm_f32_to_s16(const float * samples, size_t n) {
    std::string bytes(n * sizeof(int16_t), '\0');
    for (size_t i = 0; i < n; i++) {
        const int16_t v = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, samples[i])) * 32767.0f);
        memcpy(&bytes[2 * i], &v, sizeof(v));
    }
    return bytes;
}

//
// model output modalities
//

std::vector<std::string> server_model_output_modalities(common_decision_type decision_type, bool has_cap_chat, bool has_cap_tts) {
    std::vector<std::string> out;
    switch (decision_type) {
        case COMMON_DECISION_TYPE_OPENJEV:
        case COMMON_DECISION_TYPE_LEV:
        case COMMON_DECISION_TYPE_KEV:
        case COMMON_DECISION_TYPE_NIMBLE:
        case COMMON_DECISION_TYPE_LAYA:
        case COMMON_DECISION_TYPE_CLEF:
        case COMMON_DECISION_TYPE_PPLX_DECIDER:
        case COMMON_DECISION_TYPE_VLLM_DECISION2:
        case COMMON_DECISION_TYPE_VLLM_D3:
        case COMMON_DECISION_TYPE_LFM2_D1:
        case COMMON_DECISION_TYPE_LFM2_D1_OMNI:
        case COMMON_DECISION_TYPE_H2O_LIGHTNING:
        case COMMON_DECISION_TYPE_NEMOTRON_DECISION:
        case COMMON_DECISION_TYPE_MINICPM_OCR_JEV:
        case COMMON_DECISION_TYPE_LFM3_D1:
        case COMMON_DECISION_TYPE_LFM3_D1_OMNI:
        case COMMON_DECISION_TYPE_CLEF_OMNI:
            out = {"decisions"};
            break;
        case COMMON_DECISION_TYPE_GRANITE_SWITCH:
            out = {"text", "decisions"};
            break;
        default:
            // a tts-only model cannot generate text
            if (has_cap_chat || !has_cap_tts) {
                // fallback when there is no decision type or the metadata is bad
                out = {"text"};
            }
            break;
    }
    if (has_cap_tts) {
        out.push_back("audio");
    }
    return out;
}

std::vector<std::string> server_model_output_modalities(const llama_model * model, bool has_cap_chat, bool has_cap_tts) {
    return server_model_output_modalities(common_get_decision_type(model), has_cap_chat, has_cap_tts);
}

json server_model_architecture_json(
        bool inp_image,
        bool inp_audio,
        bool inp_video,
        const std::vector<std::string> & output_modalities) {
    std::vector<std::string> input_modalities = {"text"};
    if (inp_image) {
        input_modalities.push_back("image");
    }
    if (inp_audio) {
        input_modalities.push_back("audio");
    }
    if (inp_video) {
        input_modalities.push_back("video");
    }

    return {
        {"input_modalities",  input_modalities},
        {"output_modalities", output_modalities},
    };
}

//
// lora utils
//

bool lora_all_alora(const std::vector<common_adapter_lora_info> & loras) {
    bool found_alora = false;
    for (const auto & lora : loras) {
        if (lora.scale != 0) {
            if (llama_adapter_get_alora_n_invocation_tokens(lora.ptr) == 0) {
                return false;
            }
            found_alora = true;
        }
    }
    return found_alora;
}

bool lora_should_clear_cache(
        const std::vector<common_adapter_lora_info> & current,
        const std::vector<common_adapter_lora_info> & next) {

    if (are_lora_equal(current, next)) {
        return false;
    }

    return (
        !(lora_get_enabled_ids(current).empty() || lora_all_alora(current)) ||
        !lora_all_alora(next));
}

std::map<int, float> parse_lora_request(const json & data) {
    std::map<int, float> lora;

    // set value
    for (const auto & entry : data) {
        int id      = json_value(entry, "id", -1);
        float scale = json_value(entry, "scale", 0.0f);
        lora[id] = scale;
    }

    return lora;
}

// a scale-0 adapter is not applied (llama_context drops it), so two lists differing only in those are the same config
bool are_lora_equal(
        const std::vector<common_adapter_lora_info> & l1,
        const std::vector<common_adapter_lora_info> & l2) {
    size_t i = 0;
    size_t j = 0;
    while (true) {
        while (i < l1.size() && l1[i].scale == 0.0f) {
            i++;
        }
        while (j < l2.size() && l2[j].scale == 0.0f) {
            j++;
        }
        if (i == l1.size() || j == l2.size()) {
            return i == l1.size() && j == l2.size();
        }
        // we don't check lora.path to reduce the time complexity
        if (l1[i].scale != l2[j].scale || l1[i].ptr != l2[j].ptr) {
            return false;
        }
        i++;
        j++;
    }
}

std::string lora_content_id(const common_adapter_lora_info & la) {
    static std::mutex mtx;
    static std::unordered_map<std::string, std::string> by_path;

    std::lock_guard<std::mutex> lock(mtx);

    const auto it = by_path.find(la.path);
    if (it != by_path.end()) {
        return it->second;
    }

    std::string id;
    std::ifstream f(la.path, std::ios::binary);
    if (f) {
        XXH3_state_t * st = XXH3_createState();
        XXH3_128bits_reset(st);
        std::vector<char> buf(1 << 20);
        while (f) {
            f.read(buf.data(), (std::streamsize) buf.size());
            const std::streamsize n = f.gcount();
            if (n > 0) {
                XXH3_128bits_update(st, buf.data(), (size_t) n);
            }
        }
        const XXH128_hash_t h = XXH3_128bits_digest(st);
        XXH3_freeState(st);
        if (!f.bad()) {
            char hex[33];
            snprintf(hex, sizeof(hex), "%016llx%016llx", (unsigned long long) h.high64, (unsigned long long) h.low64);
            id = hex;
        }
    }
    if (id.empty()) {
        // an adapter whose file cannot be read again is still one adapter: its path names it, and no other file can
        // share that id with it
        id = "path:" + la.path;
        SRV_WRN("lora: cannot read '%s' to name its content, its states are keyed by the path\n", la.path.c_str());
    }

    by_path.emplace(la.path, id);
    return id;
}

server_lora_id lora_identity(const std::vector<common_adapter_lora_info> & loras) {
    std::vector<std::string> parts;
    for (const auto & la : loras) {
        if (la.scale == 0.0f) {
            continue;
        }
        const bool alora = la.ptr != nullptr && llama_adapter_get_alora_n_invocation_tokens(la.ptr) > 0;
        // %.9g gives a float back bit for bit
        parts.push_back(lora_content_id(la) + string_format(":%.9g", la.scale) + (alora ? ":a" : ""));
    }
    std::sort(parts.begin(), parts.end());

    server_lora_id id;
    for (const auto & p : parts) {
        if (!id.key.empty()) {
            id.key += ',';
        }
        id.key += p;
    }
    return id;
}

bool lora_all_alora(const server_lora_id & id) {
    if (id.base()) {
        return false;
    }
    size_t start = 0;
    while (start <= id.key.size()) {
        size_t end = id.key.find(',', start);
        if (end == std::string::npos) {
            end = id.key.size();
        }
        if (end - start < 2 || id.key.compare(end - 2, 2, ":a") != 0) {
            return false;
        }
        start = end + 1;
    }
    return true;
}

bool are_lora_equal(const server_lora_id & l1, const server_lora_id & l2) {
    return l1 == l2;
}

bool lora_should_clear_cache(const server_lora_id & current, const server_lora_id & next) {
    if (current == next) {
        return false;
    }

    return !(current.base() || lora_all_alora(current)) || !lora_all_alora(next);
}

std::vector<size_t> lora_get_enabled_ids(const std::vector<common_adapter_lora_info> & loras) {
    std::vector<size_t> enabled_ids;
    for (size_t i = 0; i < loras.size(); ++i) {
        if (loras[i].scale > 0) {
            enabled_ids.push_back(i);
        }
    }
    return enabled_ids;
}

//
// base64 utils (TODO: use the base64::decode from base64.hpp)
//

static const std::string base64_chars =
             "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
             "abcdefghijklmnopqrstuvwxyz"
             "0123456789+/";

static inline bool is_base64(uint8_t c) {
    return (isalnum(c) || (c == '+') || (c == '/'));
}

static inline raw_buffer base64_decode(const std::string & encoded_string) {
    int i = 0;
    int j = 0;
    int in_ = 0;

    int in_len = encoded_string.size();

    uint8_t char_array_4[4];
    uint8_t char_array_3[3];

    raw_buffer ret;

    while (in_len-- && (encoded_string[in_] != '=') && is_base64(encoded_string[in_])) {
        char_array_4[i++] = encoded_string[in_]; in_++;
        if (i == 4) {
            for (i = 0; i < 4; i++) {
                char_array_4[i] = base64_chars.find(char_array_4[i]);
            }

            char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
            char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
            char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];

            for (i = 0; (i < 3); i++) {
                ret.push_back(char_array_3[i]);
            }

            i = 0;
        }
    }

    if (i) {
        for (j = i; j < 4; j++) {
            char_array_4[j] = 0;
        }

        for (j = 0; j < 4; j++) {
            char_array_4[j] = base64_chars.find(char_array_4[j]);
        }

        char_array_3[0] = ((char_array_4[0]      ) << 2) + ((char_array_4[1] & 0x30) >> 4);
        char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
        char_array_3[2] = ((char_array_4[2] & 0x3) << 6) +   char_array_4[3];

        for (j = 0; j < i - 1; j++) {
            ret.push_back(char_array_3[j]);
        }
    }

    return ret;
}

//
// server_tokens implementation
//

namespace {

constexpr uint32_t SERVER_TOKENS_STATE_VERSION = 1;

uint32_t server_tokens_state_u32(size_t value) {
    if (value > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Server tokens state is too large");
    }
    return value;
}

class server_tokens_state_writer {
public:
    template <typename T>
    void write(T value) {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        const auto * ptr = reinterpret_cast<const char *>(&value);
        data.insert(data.end(), ptr, ptr + sizeof(value));
    }

    template <typename T>
    void write(const std::vector<T> & values) {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        write(server_tokens_state_u32(values.size()));
        if (values.empty()) {
            return;
        }
        const auto * ptr = reinterpret_cast<const char *>(values.data());
        data.insert(data.end(), ptr, ptr + values.size() * sizeof(T));
    }

    void write_media_chunk(const mtmd_input_chunk * chunk) {
        size_t chunk_size = 0;
        if (mtmd_input_chunk_save(chunk, nullptr, 0, &chunk_size) != 0 || chunk_size == 0) {
            throw std::runtime_error("Cannot serialize media chunk in server tokens");
        }
        std::vector<char> chunk_data(server_tokens_state_u32(chunk_size));
        if (mtmd_input_chunk_save(chunk, chunk_data.data(), chunk_data.size(), nullptr) != 0) {
            throw std::runtime_error("Cannot serialize media chunk in server tokens");
        }
        write(chunk_data);
    }

    std::vector<char> take() {
        data.resize((data.size() + sizeof(llama_token) - 1) / sizeof(llama_token) * sizeof(llama_token), 0);
        return std::move(data);
    }

private:
    std::vector<char> data;
};

class server_tokens_state_reader {
public:
    server_tokens_state_reader(const char * data, size_t size) : data(data), size(size) {}

    template <typename T>
    T read() {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        if (size - pos < sizeof(T)) {
            throw std::runtime_error("Unexpected end of server tokens state");
        }
        T value;
        std::memcpy(&value, data + pos, sizeof(value));
        pos += sizeof(value);
        return value;
    }

    template <typename T>
    std::vector<T> read_vector() {
        static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
        const uint32_t n_values = read<uint32_t>();
        // reject before resizing, so that a small corrupted payload cannot request a huge allocation
        if (n_values > remaining() / sizeof(T)) {
            throw std::runtime_error("Unexpected end of server tokens state");
        }
        std::vector<T> values(n_values);
        if (n_values > 0) {
            std::memcpy(values.data(), data + pos, values.size() * sizeof(T));
            pos += values.size() * sizeof(T);
        }
        return values;
    }

    size_t remaining() const {
        return size - pos;
    }

private:
    const char * data;
    size_t size;
    size_t pos = 0;
};

} // namespace

// [media-store] media chunks deep-copied by server_tokens, with their image/audio bytes
static std::atomic<uint64_t> g_media_copies{0};
static std::atomic<uint64_t> g_media_copy_bytes{0};

void server_media_copy_stats(uint64_t & n, uint64_t & bytes) {
    n     = g_media_copies.load(std::memory_order_relaxed);
    bytes = g_media_copy_bytes.load(std::memory_order_relaxed);
}

// [media-store] the chunks are taken out of the list, not copied. A chunk's part is its place among the media chunks
// in a row with its id: the slices of one image share the image's id
server_tokens::server_tokens(mtmd::input_chunks & mtmd_chunks, bool has_mtmd) : has_mtmd(has_mtmd) {
    const bool  keyed   = server_media_enabled();
    std::string prev_id;
    uint32_t    run     = 0;
    for (size_t i = 0; i < mtmd_chunks.size(); ++i) {
        const mtmd_input_chunk * chunk = mtmd_chunks[i];
        const auto type = mtmd_input_chunk_get_type(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_tokens;
            const auto * text_tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
            for (size_t k = 0; k < n_tokens; ++k) {
                push_back(text_tokens[k]);
            }
            continue;
        }
        GGML_ASSERT(type == MTMD_INPUT_CHUNK_TYPE_IMAGE || type == MTMD_INPUT_CHUNK_TYPE_AUDIO);
        GGML_ASSERT(has_mtmd);

        const char * id_c = mtmd_input_chunk_get_id(chunk);
        const std::string id = id_c != nullptr ? id_c : "";
        run = !id.empty() && id == prev_id ? run + 1 : 0;
        prev_id = id;

        server_media_ref ref;
        ref.meta = server_media_chunk(mtmd_input_chunks_take(mtmd_chunks.ptr.get(), i), mtmd_input_chunk_free);
        ref.part = run;
        if (!mtmd_input_chunk_is_placeholder(ref.meta.get())) {
            ref.full = ref.meta;
        }
        if (keyed) {
            ref.key = server_media_chunk_key(ref.meta.get(), ref.part);
        }

        const size_t n_tokens = mtmd_input_chunk_get_n_tokens(ref.meta.get());
        const size_t start_idx = mut().size();
        mut().insert(mut().end(), n_tokens, LLAMA_TOKEN_NULL);
        map_idx_to_media[start_idx] = std::move(ref);
    }
}

server_tokens::server_tokens(const llama_tokens & tokens, bool has_mtmd) : has_mtmd(has_mtmd), tokens(tokens) {
}

// [token-share] over a list held elsewhere: the map is empty - a prompt with media is never shared this way
server_tokens::server_tokens(std::shared_ptr<const llama_tokens> shared, bool has_mtmd)
        : has_mtmd(has_mtmd), shared_tokens(std::move(shared)) {
}

// [token-share] the owned list, copied out of the shared one if there is one: what every mutation goes through
llama_tokens & server_tokens::mut() {
    if (shared_tokens) {
        tokens = *shared_tokens;
        shared_tokens.reset();
    }
    return tokens;
}

// [token-share] the list as one immutable shared list, moved into it the first time
std::shared_ptr<const llama_tokens> server_tokens::freeze() {
    if (!shared_tokens) {
        shared_tokens = std::make_shared<const llama_tokens>(std::move(tokens));
    }
    return shared_tokens;
}

llama_pos server_tokens::pos_next(int64_t n_tokens) const {
    if (!has_mtmd) {
        if (n_tokens < 0) {
            return view().size();
        }

        return n_tokens;
    }

    if (n_tokens < 0) {
        llama_pos res = view().size();

        for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ++it) {
            const auto & chunk = it->second;
            res += mtmd_input_chunk_get_n_pos(chunk.get()) - mtmd_input_chunk_get_n_tokens(chunk.get());
        }

        return res;
    }

    int64_t idx = 0;
    llama_pos pos = 0;

    GGML_ASSERT(n_tokens <= (int64_t)view().size());

    while (idx < n_tokens) {
        const auto media_it = map_idx_to_media.find(idx);
        if (media_it != map_idx_to_media.end()) {
            const auto & chunk = media_it->second;
            const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk.get());
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(chunk.get());

            pos += n_pos;
            idx += n_tok;
        } else {
            pos++;
            idx++;
        }
    }

    return pos;
}

size_t server_tokens::size_up_to_pos(llama_pos max_pos) const {
    if (!has_mtmd) {
        return std::min((size_t)max_pos, view().size());
    }

    size_t idx = 0;
    llama_pos pos = 0;

    while (idx < view().size()) {
        const auto media_it = map_idx_to_media.find(idx);
        if (media_it != map_idx_to_media.end()) {
            const auto & chunk = media_it->second;
            const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk.get());
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(chunk.get());

            pos += n_pos;
            idx += n_tok;
        } else {
            pos++;
            idx++;
        }

        if (pos >= max_pos) {
            break;
        }
    }

    return idx;
}

llama_pos server_tokens::n_pos_of(size_t n) const {
    n = std::min(n, view().size());
    llama_pos pos = (llama_pos) n;
    for (const auto & [start, chunk] : map_idx_to_media) {
        if (start >= n) {
            break;
        }
        const size_t end = start + mtmd_input_chunk_get_n_tokens(chunk.get());
        pos += mtmd_input_chunk_get_n_pos(chunk.get()) - (llama_pos) (std::min(end, n) - start);
    }
    return pos;
}

size_t server_tokens::n_tokens_below_pos(llama_pos p) const {
    if (p <= 0) {
        return 0;
    }
    size_t    idx = 0;
    llama_pos pos = 0;
    for (const auto & [start, chunk] : map_idx_to_media) {
        const size_t run = start - idx;
        if (pos + (llama_pos) run >= p) {
            return idx + (size_t) (p - pos);
        }
        idx  = start + mtmd_input_chunk_get_n_tokens(chunk.get());
        pos += (llama_pos) run + mtmd_input_chunk_get_n_pos(chunk.get());
        if (pos >= p) {
            return idx;
        }
    }
    return std::min(view().size(), idx + (size_t) (p - pos));
}

std::string server_tokens::str() const {
    std::ostringstream oss;
    oss << "tokens: ";
    for (size_t idx = 0; idx < view().size(); ++idx) {
        llama_token t = view()[idx];
        oss << "idx:" << idx << " ";
        if (t == LLAMA_TOKEN_NULL) {
            oss << "<embd> ";
        } else {
            oss << t << " ";
        }
    }
    oss << "\n";
    oss << "image idx: ";
    for (const auto & it : map_idx_to_media) {
        oss << it.first << ", ";
    }
    return oss.str();
}

bool server_tokens::has_media() const {
    return !map_idx_to_media.empty();
}

const server_media_ref & server_tokens::find_chunk(size_t idx) const {
    auto it = map_idx_to_media.find(idx);
    if (it != map_idx_to_media.end()) {
        return it->second;
    }
    throw std::runtime_error("Chunk not found");
}

const server_media_ref * server_tokens::find_chunk_at(size_t idx) const {
    auto it = map_idx_to_media.find(idx);
    return it != map_idx_to_media.end() ? &it->second : nullptr;
}

std::vector<std::pair<size_t, server_media_ref>> server_tokens::media_chunks() const {
    std::vector<std::pair<size_t, server_media_ref>> out;
    out.reserve(map_idx_to_media.size());
    for (const auto & [idx, ref] : map_idx_to_media) {
        out.emplace_back(idx, ref);
    }
    return out;
}

std::pair<const server_media_ref *, size_t> server_tokens::find_next_media_chunk(size_t idx) const {
    auto it = map_idx_to_media.upper_bound(idx);
    if (it != map_idx_to_media.end()) {
        return { &it->second, it->first };
    }
    return { nullptr, 0 };
}

void server_tokens::push_back(llama_token tok) {
    if (tok == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("Invalid token");
    }
    mut().emplace_back(tok);
}

void server_tokens::push_back(const server_media_ref & ref) {
    GGML_ASSERT(has_mtmd && ref);
    const size_t start_idx = mut().size();
    mut().insert(mut().end(), mtmd_input_chunk_get_n_tokens(ref.get()), LLAMA_TOKEN_NULL);
    map_idx_to_media[start_idx] = ref;
}

// [delta-media] the identity of a chunk a record kept: which part of its file it is - a run of chunks sharing one
// id are slices of one file, as the tokenizer counts them - and the key the store files its data under
static void media_ref_identify(server_media_ref & ref, const server_media_ref * prev) {
    const char * id_c    = mtmd_input_chunk_get_id(ref.meta.get());
    const std::string id = id_c != nullptr ? id_c : "";
    if (!id.empty() && prev != nullptr) {
        const char * prev_id = mtmd_input_chunk_get_id(prev->meta.get());
        if (prev_id != nullptr && id == prev_id) {
            ref.part = prev->part + 1;
        }
    }
    if (server_media_enabled()) {
        ref.key = server_media_chunk_key(ref.meta.get(), ref.part);
    }
}

// [delta-media] a chunk a record kept: its metadata names the chunk, and the store files the data under a key of
// that metadata, so a prompt built from a record can still find the bytes while any prompt holds them
void server_tokens::push_back_chunk(server_media_chunk meta) {
    GGML_ASSERT(has_mtmd && meta);
    server_media_ref ref;
    ref.meta = std::move(meta);
    media_ref_identify(ref, map_idx_to_media.empty() ? nullptr : &map_idx_to_media.rbegin()->second);
    const size_t start_idx = mut().size();
    mut().insert(mut().end(), mtmd_input_chunk_get_n_tokens(ref.meta.get()), LLAMA_TOKEN_NULL);
    map_idx_to_media[start_idx] = std::move(ref);
}

// why a chunk has no supply left: the store entry was dropped, the tower rows were evicted, or neither was ever
// there. Used by the pin at admission and by the assertion-class throw of ensure_data
static std::string media_supply_missing(const server_media_ref & ref) {
    if (ref.key_empty()) {
        return "no key, no file and no tower rows";
    }
    std::string why = "no bytes in the media store";
    const std::string m = server_media_last_drop(ref.key);
    if (!m.empty()) {
        why += " (" + m + ")";
    }
    if (server_embd_enabled()) {
        const std::string e = server_embd_last_drop(server_embd_key_of(ref.key));
        why += e.empty() ? ", no tower rows" : ", tower rows gone (" + e + ")";
    } else {
        why += ", the tower-row store is off";
    }
    why += ", no file";
    return why;
}

// [media-pin] hold what the prefill will need for every chunk: tower rows pinned in the embd store (preferred),
// bytes held from the media store, or the file the prompt already holds
bool server_tokens::pin_media(const server_media_ref ** lost) const {
    bool all = true;
    for (const auto & [idx, ref] : map_idx_to_media) {
        bool ok = ref.has_data();
        if (!ref.key_empty()) {
            if (server_embd_enabled()) {
                if (!ref.embd_pin) {
                    ref.embd_pin = server_embd_pin(server_embd_key_of(ref.key));
                }
                if (ref.embd_pin) {
                    ok = true;
                }
            }
            if (!ok && !ref.full) {
                ref.full = server_media_find(ref.key);
                if (ref.full) {
                    ok = true;
                }
            }
        }
        if (ref.file) {
            ok = true;
        }
        if (!ok) {
            if (lost != nullptr && *lost == nullptr) {
                *lost = &ref;
            }
            SRV_WRN("[media-store] chunk %zu cannot be pinned: %s\n", idx, media_supply_missing(ref).c_str());
            all = false;
        }
    }
    return all;
}

// [delta-media] the token index a restore of this prompt must reach to have every chunk with no supply in the KV:
// the end of the deepest such chunk, 0 when every chunk has a supply
size_t server_tokens::media_restore_floor() const {
    size_t floor = 0;
    for (const auto & [idx, ref] : map_idx_to_media) {
        if (ref.has_data() || ref.file || ref.embd_pin || ref.full) {
            continue;
        }
        const int n = mtmd_input_chunk_get_n_tokens(ref.get());
        floor = std::max(floor, idx + (size_t) std::max(0, n));
    }
    return floor;
}

void server_tokens::push_back_placeholder(const server_media_ref & ref) {
    GGML_ASSERT(has_mtmd && ref);
    // no file: a prompt that is not going to encode the chunk must not hold its bytes in the store
    server_media_ref out;
    out.key  = ref.key;
    out.part = ref.part;
    out.decode_bytes = ref.decode_bytes;
    if (mtmd_input_chunk_is_placeholder(ref.meta.get())) {
        out.meta = ref.meta;
    } else {
        // a chunk decoded at tokenization has no metadata-only form yet; the metadata is small
        mtmd_input_chunk * ph = mtmd_input_chunk_get_placeholder(ref.meta.get());
        GGML_ASSERT(ph != nullptr && "failed to create placeholder chunk");
        out.meta = server_media_chunk(ph, mtmd_input_chunk_free);
    }
    const size_t start_idx = mut().size();
    mut().insert(mut().end(), mtmd_input_chunk_get_n_tokens(out.meta.get()), LLAMA_TOKEN_NULL);
    map_idx_to_media[start_idx] = std::move(out);
}

void server_tokens::push_back(const server_tokens & other) {
    const size_t start_idx = mut().size();
    mut().insert(mut().end(), other.view().begin(), other.view().end());
    if (!other.map_idx_to_media.empty()) {
        // Assert if we are copying MTMD chunks to a server_tokens that does not have mtmd.
        // We could also just check, but this will prevent silently dropping MTMD data.
        GGML_ASSERT(has_mtmd);
        for (const auto & [idx, ref] : other.map_idx_to_media) {
            map_idx_to_media[start_idx + idx] = ref;
        }
    }
}

void server_tokens::insert(const llama_tokens & inp_tokens) {
    mut().insert(mut().end(), inp_tokens.begin(), inp_tokens.end());
}

void server_tokens::insert(const llama_token * inp_tokens, size_t n) {
    mut().insert(mut().end(), inp_tokens, inp_tokens + n);
}

const llama_tokens & server_tokens::get_tokens() const {
    GGML_ASSERT(!has_mtmd);
    return view();
}

std::vector<char> server_tokens::serialize() const {
    static_assert(sizeof(llama_token) == sizeof(uint32_t), "unexpected llama_token size");

    server_tokens_state_writer writer;
    writer.write((llama_token) LLAMA_TOKEN_NULL);
    writer.write(SERVER_TOKENS_STATE_VERSION);
    writer.write(view());

    std::vector<uint32_t> media_keys;
    media_keys.reserve(map_idx_to_media.size());
    for (const auto & item : map_idx_to_media) {
        media_keys.push_back(server_tokens_state_u32(item.first));
    }
    writer.write(media_keys);

    for (const auto & item : map_idx_to_media) {
        writer.write_media_chunk(item.second.get());
    }

    return writer.take();
}

server_tokens server_tokens::deserialize(const llama_tokens & packed, bool has_mtmd) {
    static_assert(sizeof(llama_token) == sizeof(uint32_t), "unexpected llama_token size");

    if (packed.empty() || packed[0] != LLAMA_TOKEN_NULL) {
        // plain token list, as written by older versions
        return server_tokens(packed, has_mtmd);
    }

    server_tokens_state_reader reader(reinterpret_cast<const char *>(packed.data()), packed.size() * sizeof(llama_token));
    reader.read<llama_token>(); // format marker
    if (reader.read<uint32_t>() != SERVER_TOKENS_STATE_VERSION) {
        throw std::runtime_error("Unsupported server tokens state version");
    }

    const llama_tokens tokens = reader.read_vector<llama_token>();

    // the media start indices, followed by the media chunks in the same order
    const std::vector<uint32_t> media_keys = reader.read_vector<uint32_t>();
    if (!media_keys.empty() && !has_mtmd) {
        throw std::runtime_error("Cannot restore media tokens without an mmproj");
    }

    server_tokens result(tokens, has_mtmd);

    for (const uint32_t key : media_keys) {
        const size_t start_idx = key;
        const std::vector<char> chunk_data = reader.read_vector<char>();
        if (chunk_data.empty()) {
            throw std::runtime_error("Cannot load media chunk from server tokens state");
        }

        mtmd_input_chunk * chunk = mtmd_input_chunk_load(chunk_data.data(), chunk_data.size());
        if (!chunk) {
            throw std::runtime_error("Cannot load media chunk from server tokens state");
        }
        server_media_ref ref;
        ref.meta = server_media_chunk(chunk, mtmd_input_chunk_free);
        // [delta-media] a prompt read back from a record names its chunks to the store, as one tokenized from its
        // files does: the data of a chunk some other prompt still holds is then found instead of lost
        media_ref_identify(ref, result.map_idx_to_media.empty() ? nullptr : &result.map_idx_to_media.rbegin()->second);
        result.map_idx_to_media[start_idx] = std::move(ref);
    }

    if (reader.remaining() >= sizeof(llama_token)) {
        throw std::runtime_error("Trailing data in server tokens state");
    }

    return result;
}

llama_tokens server_tokens::get_text_tokens() const {
    llama_tokens res;
    res.reserve(view().size());
    for (llama_token t : view()) {
        if (t != LLAMA_TOKEN_NULL) {
            res.push_back(t);
        }
    }
    return res;
}

void server_tokens::get_text_tokens(llama_tokens & out) const {
    out.clear();
    for (llama_token t : view()) {
        if (t != LLAMA_TOKEN_NULL) {
            out.push_back(t);
        }
    }
}

void server_tokens::set_token(llama_pos pos, llama_token id) {
    // this cannot keep map_idx_to_media in sync, so the prompt must hold no media
    // note: the cache reuse loop calls this for text-only prompts on a multimodal server
    GGML_ASSERT(!has_media());
    mut()[pos] = id;
}

void server_tokens::keep_first(size_t n) {
    GGML_ASSERT(n <= view().size());
    if (n == view().size()) {
        return; // nothing to do
    }
    if (has_mtmd) {
        // we throw an error if we try to remove a token in the middle of an image
        // for ex. with input of 5 text tokens and 2 images:
        //    [0] [1] [2] [3] [4] [img0] [img0] [img0] [img1] [img1]
        // n  1   2   3   4   5   6      7      8      9      10
        // allowed to resize      ^                    ^
        // disallowed to resize          ^      ^             ^
        if (n > 0) {
            // make sure we never remove tokens in the middle of an image
            // note that the case where we keep a full image at the end is allowed:
            //   tokens[n - 1] == LLAMA_TOKEN_NULL && tokens[n] != LLAMA_TOKEN_NULL
            if (view()[n - 1] == LLAMA_TOKEN_NULL && view()[n] == LLAMA_TOKEN_NULL) {
                find_chunk(n); // will throw an error if the cut is not at a chunk boundary
            }
        }
        // remove all image chunks that are not used anymore
        for (auto it = map_idx_to_media.begin(); it != map_idx_to_media.end(); ) {
            size_t idx = it->first;
            if (idx >= n) {
                it = map_idx_to_media.erase(it);
            } else {
                ++it;
            }
        }
    }
    mut().resize(n);
}

std::string server_tokens::detokenize(const llama_context * ctx, bool special) const {
    llama_tokens text_tokens;
    text_tokens.reserve(view().size());
    for (const auto & t : view()) {
        if (t != LLAMA_TOKEN_NULL) {
            text_tokens.push_back(t);
        }
    }
    return common_detokenize(ctx, text_tokens, special);
}

size_t server_tokens::get_common_prefix(const server_tokens & b) const {
    const llama_tokens & a_toks = view();
    const llama_tokens & b_toks = b.view();
    const size_t max_idx = std::min(a_toks.size(), b_toks.size());

    if (!has_mtmd) {
        for (size_t i = 0; i < max_idx; ++i) {
            if (a_toks[i] == b_toks[i]) {
                continue;
            }

            return i;
        }

        return max_idx;
    }

    for (size_t i = 0; i < max_idx; ++i) {
        const llama_token ai = a_toks[i];
        const llama_token bi = b_toks[i];

        if (ai == LLAMA_TOKEN_NULL && bi == LLAMA_TOKEN_NULL) {
            const auto & a_chunk =   find_chunk(i);
            const auto & b_chunk = b.find_chunk(i);

            GGML_ASSERT(a_chunk && b_chunk);

            // the id is the SHA-256 of the media bytes; a chunk without one is never taken for another
            const char * id_ai = mtmd_input_chunk_get_id(a_chunk.get());
            const char * id_bi = mtmd_input_chunk_get_id(b_chunk.get());
            const bool   same  = id_ai != nullptr && id_bi != nullptr && id_ai[0] != '\0' && strcmp(id_ai, id_bi) == 0;

            const size_t n_tok_a = mtmd_input_chunk_get_n_tokens(a_chunk.get());
            const size_t n_tok_b = mtmd_input_chunk_get_n_tokens(b_chunk.get());

            if (same && n_tok_a == n_tok_b) {
                GGML_ASSERT(n_tok_a > 0 && "Invalid media chunk"); // should never happen
                i += n_tok_a - 1; // will be +1 by the for loop
                continue;
            }

            return i;
        }

        if (ai == bi) {
            continue;
        }

        return i;
    }

    return max_idx; // all tokens are equal
}

server_tokens::prompt_hash server_tokens::get_hash() const {
    std::string buf;
    const auto append = [&buf](const void * data, size_t len) {
        buf.append((const char *) data, len);
    };

    // the size first, so the media fields cannot pass for tokens
    const uint64_t n_tokens = view().size();
    append(&n_tokens, sizeof(n_tokens));
    append(view().data(), view().size() * sizeof(llama_token));

    for (const auto & [idx, chunk] : map_idx_to_media) {
        const std::string_view id = mtmd_input_chunk_get_id(chunk.get());
        const uint64_t fields[]   = { idx, mtmd_input_chunk_get_n_tokens(chunk.get()), id.size() };
        append(fields, sizeof(fields));
        append(id.data(), id.size());
    }

    return hash_sha256(buf.data(), buf.size());
}

common_chat_msg_spans server_tokens::find_message_spans(const common_chat_msg_delimiters & delims) const {
    std::map<size_t, size_t> skips;
    for (const auto & it : map_idx_to_media) {
        skips[it.first] = mtmd_input_chunk_get_n_tokens(it.second.get());
    }
    return delims.split(view(), skips);
}

// [respell] The bytes a token list spells, from `i` on. A token boundary is not a byte boundary, so a suffix is
// compared as the pieces it is made of: two detokenizations of the same text can differ at the seam where a
// tokenizer would have merged across it, and the pieces are what the model is conditioned on
static bool server_tokens_pieces(const llama_vocab * vocab, const llama_tokens & tokens, size_t i, std::string & out) {
    out.clear();

    for (; i < tokens.size(); ++i) {
        if (tokens[i] == LLAMA_TOKEN_NULL) {
            return false; // media: no piece to compare, the caller has to skip the prompt
        }
        out += common_token_to_piece(vocab, tokens[i], /*special*/ true);
    }

    return true;
}

server_respell server_tokens::respell(const llama_context * ctx, const server_tokens & cached, bool control_ok) const {
    server_respell res;

    // a media chunk has no piece to compare, and a control token is compared by the text it renders rather than by
    // what the model reads: a reply that spelled "<|im_end|>" as text must not take the cached control token
    if (ctx == nullptr || has_media() || cached.has_media() || empty() || cached.empty()) {
        return res;
    }

    // the media-free views: a sequence with a media chunk has no piece to compare, and one without it has the same
    // tokens either way (get_tokens() refuses a server that merely has a projector loaded)
    const llama_tokens mine = get_text_tokens();
    const llama_tokens old  = cached.get_text_tokens();

    const size_t lcp = cached.get_common_prefix(*this);

    // the prompt is the shorter of the two: nothing is past the divergence to take, and a prefix is already
    // reused as it is
    if (lcp == 0 || lcp >= cached.size() || lcp >= size()) {
        return res;
    }

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    std::string old_bytes;
    std::string new_bytes;

    if (!server_tokens_pieces(vocab, old, lcp, old_bytes) || !server_tokens_pieces(vocab, mine, lcp, new_bytes)) {
        return res;
    }

    // the bytes both spellings agree on. They are the same text up to here, spelled differently
    const size_t agree = std::mismatch(old_bytes.begin(), old_bytes.end(), new_bytes.begin(), new_bytes.end()).first
                       - old_bytes.begin();

    if (agree == 0) {
        return res;
    }

    // the longest offset that is a token boundary on both sides and inside those bytes: the cached run may be taken
    // up to it and the prompt's own tokens carry on from it, so every token in the result is a token one of the two
    // spellings already had. A boundary in one is not a boundary in the other - that is what a divergence is - and a
    // fragment between two boundaries is text the tokenizer cannot spell on its own (its dummy prefix makes the
    // fragment start a word), which is why nothing here tokenizes a fragment
    std::vector<size_t> cum_old(1, 0);
    std::vector<size_t> cum_new(1, 0);

    for (size_t i = lcp; i < old.size(); ++i) {
        if (old[i] == LLAMA_TOKEN_NULL) {
            return res;
        }
        cum_old.push_back(cum_old.back() + common_token_to_piece(vocab, old[i], true).size());
    }
    for (size_t i = lcp; i < mine.size(); ++i) {
        if (mine[i] == LLAMA_TOKEN_NULL) {
            return res;
        }
        cum_new.push_back(cum_new.back() + common_token_to_piece(vocab, mine[i], true).size());
    }

    size_t taken     = 0;
    size_t old_taken = 0;

    // the longest common boundary pair at or below `cap`: `taken` cached tokens and `old_taken` prompt tokens
    // cover the same bytes, and the splice keeps every token one of the two spellings already had
    const auto walk = [&](size_t cap) {
        taken     = 0;
        old_taken = 0;

        for (size_t i = 0, j = 0; i < cum_old.size() && j < cum_new.size(); ) {
            if (cum_old[i] == cum_new[j]) {
                if (cum_old[i] > cap) {
                    break;
                }
                taken     = i;
                old_taken = j;
                ++i;
                ++j;
            } else if (cum_old[i] < cum_new[j]) {
                ++i;
            } else {
                ++j;
            }
        }
    };

    walk(agree);

    if (taken == 0) {
        SRV_DBG("[respell] no: no boundary in common inside the %zu byte(s) both spellings agree on\n", agree);
        return res;
    }

    // a control token taken for text would change what the model reads, and the run stops being equivalent there.
    // One the prompt spells with the same token at the same bytes says the same thing either way, so a take that
    // crosses it still leaves the model reading the prompt it was sent - and a reply is bounded by exactly those
    // tokens, so without crossing them a re-render that says the model's own bytes is refused whole
    for (size_t i = 0; i < taken; ++i) {
        if (!llama_vocab_is_control(vocab, old[lcp + i]) && !llama_vocab_is_eog(vocab, old[lcp + i])) {
            continue;
        }

        if (!control_ok) {
            SRV_DBG("[respell] no: the cached run holds a control token at %zu\n", lcp + i);
            return res;
        }

        // the prompt's own token starting at this byte offset, when it starts one there: a boundary the walk
        // found, or none when the prompt spells these bytes as ordinary text
        const size_t   off = cum_old[i];
        const auto     it  = std::lower_bound(cum_new.begin(), cum_new.end(), off);
        const size_t   j   = it != cum_new.end() && *it == off ? (size_t) (it - cum_new.begin()) : cum_new.size();

        if (j < cum_new.size() - 1 && mine[lcp + j] == old[lcp + i]) {
            continue; // the prompt spells this control token itself
        }

        // stop before it: the take keeps only what the two spellings agree on below the token
        walk(off);

        if (taken == 0) {
            SRV_DBG("[respell] no: the cached run holds a control token at %zu the prompt does not spell\n", lcp + i);
            return res;
        }
        break;
    }

    llama_tokens out;
    out.reserve(mine.size() + 8);
    out.insert(out.end(), old.begin(), old.begin() + lcp + taken);
    out.insert(out.end(), mine.begin() + lcp + old_taken, mine.end());

    // the whole point is that nothing said changes: a spelling that does not detokenize to exactly the bytes the
    // client sent is not an equivalent prefix, whatever its pieces added up to
    const std::string want = detokenize(ctx, /*special*/ true);
    const server_tokens candidate(out, has_mtmd);

    if (candidate.detokenize(ctx, /*special*/ true) != want) {
        SRV_DBG("[respell] no: the respelled prompt does not detokenize to the same %zu byte(s)\n", want.size());
        return res;
    }

    res.lcp          = (int) lcp;
    res.cached_taken = (int) taken;
    res.old_taken    = (int) old_taken;
    res.added        = (int) out.size() - (int) mine.size();
    res.tokens       = std::move(out);

    return res;
}

bool server_tokens::validate(const struct llama_context * ctx) const {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    size_t n_media = 0;

    for (size_t i = 0; i < view().size(); ++i) {
        const auto & t = view()[i];
        if (t == LLAMA_TOKEN_NULL) {
            try {
                const auto & chunk = find_chunk(i);
                if (mtmd_input_chunk_get_type(chunk.get()) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    return false;
                }
                const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk.get());
                const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk.get());
                if (n_tokens == 0 || n_pos <= 0 || n_tokens > view().size() - i) {
                    return false;
                }
                for (size_t j = i; j < i + n_tokens; ++j) {
                    if (view()[j] != LLAMA_TOKEN_NULL) {
                        return false;
                    }
                }
                ++n_media;
                i += n_tokens - 1;
            } catch (const std::exception & e) {
                return false;
            }
        } else if (t < 0 || t >= n_vocab) {
            return false;
        }
    }
    return n_media == map_idx_to_media.size();
}

// [media-store] the chunks one file makes, decoded on their own: the data does not depend on where the file sits in
// a prompt (what does - a lead pad, an image index - is metadata, kept from the prompt's own chunk)
static std::vector<mtmd::input_chunk_ptr> media_decode_file(mtmd_context * mctx, const std::vector<uint8_t> & file) {
    mtmd::bitmap bmp(mtmd_helper_bitmap_init_from_buf(mctx, file.data(), file.size(), false, mtmd_helper_init_opt_default()).bitmap);
    if (!bmp.ptr) {
        throw std::runtime_error("Failed to load image or audio file");
    }
    mtmd_input_part part = { nullptr, bmp.ptr.get() };
    const mtmd_input_part * parts[] = { &part };
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(mctx, chunks.ptr.get(), parts, 1, /* add_special */ false) != 0) {
        throw std::runtime_error("Failed to tokenize media file");
    }
    server_media_note_decode();
    std::vector<mtmd::input_chunk_ptr> out;
    for (size_t i = 0; i < chunks.size(); i++) {
        if (mtmd_input_chunk_get_type(chunks[i]) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
            out.emplace_back(mtmd_input_chunks_take(chunks.ptr.get(), i));
        }
    }
    return out;
}

// [media-store] decode `file` and give the data to every ref in `refs` (all of that file, none with data yet),
// taking the bytes out of `r`. The decoded chunks are moved into the refs' metadata, never copied
static void media_fill(mtmd_context * mctx, const std::vector<const server_media_ref *> & refs, server_media_reservation & r) {
    std::vector<mtmd::input_chunk_ptr> src;
    for (const server_media_ref * ref : refs) {
        if ((ref->full = server_media_find(ref->key))) {
            continue;
        }
        if (src.empty() || !src[ref->part % src.size()]) {
            src = media_decode_file(mctx, *ref->file);
            if (src.empty()) {
                throw server_media_mismatch("the media file decoded to no media chunk");
            }
        }
        auto & from = src[ref->part % src.size()];
        mtmd_input_chunk * chunk = mtmd_input_chunk_graft(ref->meta.get(), from.get());
        if (chunk == nullptr) {
            throw server_media_mismatch("the decoded media does not match the chunk its header made");
        }
        from.reset();
        ref->full = server_media_intern(ref->key, chunk, r);
        GGML_ASSERT(ref->full && "media store: the reservation did not cover the decoded chunk");
    }
}

void server_tokens::bind_media(mtmd_context * mctx, const std::vector<raw_buffer> & files, const std::vector<bool> & from_header) {
    if (!server_media_enabled() || map_idx_to_media.empty()) {
        return;
    }

    // the files the header-made chunks will be decoded from, now or after their data was let go
    struct file_info {
        server_media_key  key;
        std::string       id;
        server_media_file ref;
    };
    std::vector<file_info> fi(files.size());
    size_t   new_bytes = 0;
    uint32_t new_slots = 0;
    for (size_t i = 0; i < files.size(); i++) {
        if (i >= from_header.size() || !from_header[i]) {
            continue;
        }
        fi[i].key = hash_sha256(files[i].data(), files[i].size());
        fi[i].id  = hash_sha256_hex(files[i].data(), files[i].size());
        // held from here on: a file the store has costs nothing
        if (!(fi[i].ref = server_media_find_file(fi[i].key))) {
            new_bytes += files[i].size();
            new_slots += 1;
        }
    }
    {
        server_media_reservation r;
        r.files = true;
        if (new_slots > 0) {
            const auto st = server_media_reserve(r, new_bytes, new_slots, /* wait */ true);
            if (st == SERVER_MEDIA_GONE) {
                throw server_media_gone("the client went away while its media waited for room");
            }
            if (st == SERVER_MEDIA_TOO_BIG) {
                throw std::invalid_argument(string_format("the request's media files (%zu bytes) do not fit half the media store (%zu bytes, --media-store-chunks)",
                        new_bytes, server_media_cap()));
            }
        }
        for (size_t i = 0; i < files.size(); i++) {
            if (!fi[i].id.empty() && !fi[i].ref) {
                fi[i].ref = server_media_intern_file(fi[i].key, raw_buffer(files[i]), r);
                GGML_ASSERT(fi[i].ref);
            }
        }
    }

    // what decoding a file holds at once: its pixels and every chunk of one occurrence of it
    std::map<std::string, uint64_t> decode_bytes;
    for (auto & [idx, ref] : map_idx_to_media) {
        const mtmd_input_chunk * c = ref.meta.get();
        if (!mtmd_input_chunk_is_placeholder(c)) {
            continue;
        }
        const std::string id = mtmd_input_chunk_get_id(c) ? mtmd_input_chunk_get_id(c) : "";
        for (const auto & f : fi) {
            if (!f.id.empty() && f.id == id) {
                ref.file = f.ref;
                break;
            }
        }
        if (ref.file && ref.part == 0) {
            mtmd_helper_media_meta mm;
            uint64_t px = 0;
            if (mtmd_helper_get_media_meta(ref.file->data(), ref.file->size(), mtmd_helper_init_opt_default(), &mm) == 0) {
                // the decoder's pixels, the bitmap's copy and the preprocessor's copy, 3 bytes each
                px = (uint64_t) mm.width * mm.height * 3 * 3;
            }
            decode_bytes[id] = std::max(decode_bytes[id], px);
        }
    }
    {
        // add the chunks of each occurrence: a run of parts 0..n-1
        std::map<std::string, uint64_t> run_bytes;
        for (auto & [idx, ref] : map_idx_to_media) {
            if (!ref.file) {
                continue;
            }
            const std::string id = mtmd_input_chunk_get_id(ref.meta.get());
            run_bytes[id] = (ref.part == 0 ? 0 : run_bytes[id]) + mtmd_input_chunk_get_payload_bytes(ref.meta.get());
            decode_bytes[id + "#run"] = std::max(decode_bytes[id + "#run"], run_bytes[id]);
        }
        for (auto & [idx, ref] : map_idx_to_media) {
            if (ref.file) {
                const std::string id = mtmd_input_chunk_get_id(ref.meta.get());
                ref.decode_bytes = decode_bytes[id] + decode_bytes[id + "#run"];
            }
        }
    }

    // chunks decoded at tokenization (audio, video, webp): counted in the store, shared when it has them already
    {
        size_t   bytes = 0;
        uint32_t slots = 0;
        for (const auto & [idx, ref] : map_idx_to_media) {
            if (ref.full && ref.full == ref.meta && !server_media_find(ref.key)) {
                bytes += mtmd_input_chunk_get_payload_bytes(ref.meta.get());
                slots += 1;
            }
        }
        server_media_reservation r;
        if (slots > 0) {
            const auto st = server_media_reserve(r, bytes, slots, /* wait */ true);
            if (st == SERVER_MEDIA_GONE) {
                throw server_media_gone("the client went away while its media waited for room");
            }
            if (st == SERVER_MEDIA_TOO_BIG) {
                throw std::invalid_argument(string_format("the request's media (%zu bytes) does not fit the media store (%zu bytes, --media-store-chunks)",
                        bytes, server_media_cap()));
            }
        }
        for (auto & [idx, ref] : map_idx_to_media) {
            if (!ref.full || ref.full != ref.meta) {
                continue;
            }
            // the store takes the chunk over from this prompt, its only owner
            server_media_chunk own = std::move(ref.meta);
            ref.full.reset();
            ref.full = server_media_adopt(ref.key, std::move(own), r);
            GGML_ASSERT(ref.full && "media store: the reservation did not cover the chunk");
            ref.meta = ref.full;
        }
    }

    // the data of the header-made chunks: found in the store, or decoded into it now
    std::map<std::string, std::vector<const server_media_ref *>> missing;
    size_t   need  = 0;
    uint32_t slots = 0;
    for (auto & [idx, ref] : map_idx_to_media) {
        if (!ref.file || ref.full) {
            continue;
        }
        if ((ref.full = server_media_find(ref.key))) {
            continue;
        }
        if (ref.decode_bytes > server_media_cap() / 2) {
            throw std::invalid_argument(string_format("an image needs %llu bytes to decode, more than half the media store (%zu bytes, --media-store-chunks)",
                    (unsigned long long) ref.decode_bytes, server_media_cap()));
        }
        const std::string id = mtmd_input_chunk_get_id(ref.meta.get());
        auto & v = missing[id];
        if (v.empty()) {
            need += ref.decode_bytes;
        }
        v.push_back(&ref);
        slots += 1;
    }
    if (missing.empty()) {
        return;
    }
    server_media_reservation r;
    const auto st = need <= server_media_cap() / 2 ? server_media_reserve(r, need, slots, /* wait */ true) : SERVER_MEDIA_TOO_BIG;
    if (st == SERVER_MEDIA_GONE) {
        throw server_media_gone("the client went away while its media waited for room");
    }
    if (st != SERVER_MEDIA_OK) {
        // more than the half of the store that decodes go into: the prompt goes on without the data and decodes it
        // a file at a time at prefill, each let go once in the KV
        SRV_DBG("[media-store] %zu bytes to decode do not fit half the store (%zu): decoded at prefill\n", need, server_media_cap());
        server_media_note_lazy();
        return;
    }
    SRV_DBG("[media-store] decoding %zu file(s), %zu bytes reserved\n", missing.size(), need);
    for (const auto & [id, refs] : missing) {
        media_fill(mctx, refs, r);
    }
}

server_media_status server_tokens::ensure_data(mtmd_context * mctx, size_t idx) const {
    const server_media_ref & ref = find_chunk(idx);
    if (ref.has_data()) {
        return SERVER_MEDIA_OK;
    }
    // [delta-media] the store may still hold the chunk: one read from a record has no file, and its key is what
    // names the data any other prompt of this box is still holding
    if ((ref.full = server_media_find(ref.key))) {
        return SERVER_MEDIA_OK;
    }
    if (!ref.file) {
        // nothing left to decode it from: a chunk read from a record whose data and rows were already gone before
        // admission, or a prompt tokenized for counting only. Assertion-class: a genuine bug, not a client error
        throw server_media_lost("a media chunk to encode has no data: " + media_supply_missing(ref));
    }
    // this chunk and every later one of the same file that needs it, out of one decode
    std::vector<const server_media_ref *> refs;
    uint32_t slots = 0;
    for (auto it = map_idx_to_media.find(idx); it != map_idx_to_media.end(); ++it) {
        if (it->second.file == ref.file && !it->second.has_data()) {
            refs.push_back(&it->second);
            slots++;
        }
    }
    server_media_reservation r;
    const auto st = server_media_reserve(r, ref.decode_bytes, slots, /* wait */ false);
    if (st != SERVER_MEDIA_OK) {
        if (st == SERVER_MEDIA_TOO_BIG) {
            throw std::runtime_error(string_format("a media file needs %llu bytes to decode, more than half the media store (%zu)",
                    (unsigned long long) ref.decode_bytes, server_media_cap()));
        }
        return st;
    }
    media_fill(mctx, refs, r);
    return SERVER_MEDIA_OK;
}

size_t server_tokens::drop_data_below(size_t n, bool release_pins) const {
    size_t n_dropped = 0;
    for (const auto & [idx, ref] : map_idx_to_media) {
        if (idx >= n) {
            break;
        }
        if (release_pins) {
            ref.embd_pin.reset();
        }
        if (ref.full && ref.file && ref.full != ref.meta) {
            ref.full.reset();
            n_dropped++;
        }
    }
    if (n_dropped > 0) {
        server_media_note_dropped(n_dropped);
    }
    return n_dropped;
}

size_t server_media_probe_max_chunk(mtmd_context * mctx) {
    if (mctx == nullptr || !mtmd_support_vision(mctx)) {
        return 0;
    }
    // the preprocessors cap the pixels an image is resized to: the largest chunk comes from a large image, of any
    // aspect. Placeholders: only the sizes are computed
    static const uint32_t sizes[][2] = {
        { 16384, 16384 }, { 8192, 8192 }, { 4096, 4096 }, { 2048, 2048 }, { 1024, 1024 }, { 512, 512 },
        { 16384, 1024 }, { 1024, 16384 }, { 8192, 512 }, { 512, 8192 }, { 3840, 2160 }, { 2160, 3840 }, { 64, 64 },
    };
    size_t best = 0;
    for (const auto & wh : sizes) {
        mtmd::bitmap bmp(mtmd_bitmap_init(wh[0], wh[1], nullptr));
        mtmd_input_part part = { nullptr, bmp.ptr.get() };
        const mtmd_input_part * parts[] = { &part };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        try {
            if (mtmd_tokenize_from_parts(mctx, chunks.ptr.get(), parts, 1, false) != 0) {
                continue;
            }
        } catch (const std::exception &) {
            continue;
        }
        for (size_t i = 0; i < chunks.size(); i++) {
            best = std::max(best, mtmd_input_chunk_get_payload_bytes(chunks[i]));
        }
    }
    return best;
}

void server_tokens::release_media() const {
    for (const auto & [idx, ref] : map_idx_to_media) {
        if (ref.full && ref.full == ref.meta) {
            // decoded at tokenization: the metadata-only form instead
            if (mtmd_input_chunk * ph = mtmd_input_chunk_get_placeholder(ref.meta.get())) {
                ref.meta = server_media_chunk(ph, mtmd_input_chunk_free);
            }
        }
        ref.full.reset();
        ref.file.reset();
        ref.embd_pin.reset();
    }
}

server_tokens server_tokens::clone(bool with_data) const {
    server_tokens res;
    res.has_mtmd = has_mtmd;
    // [token-share] a shared list stays shared, and an owned one is copied into a list of its own
    res.tokens   = tokens;
    res.shared_tokens = shared_tokens;
    for (const auto & [idx, ref] : map_idx_to_media) {
        if (with_data || !ref.full || mtmd_input_chunk_is_placeholder(ref.get())) {
            res.map_idx_to_media[idx] = ref;
            if (!with_data) {
                res.map_idx_to_media[idx].embd_pin.reset();
            }
        } else {
            server_tokens one;
            one.has_mtmd = true;
            one.push_back_placeholder(ref);
            res.map_idx_to_media[idx] = std::move(one.map_idx_to_media.begin()->second);
        }
    }
    return res;
}

void server_tokens::assign(const server_tokens & other) {
    if (this == &other) {
        return;
    }
    has_mtmd         = other.has_mtmd;
    if (other.shared_tokens) {
        shared_tokens = other.shared_tokens;
        tokens.clear();
    } else {
        shared_tokens = nullptr;
        tokens        = other.tokens;
    }
    map_idx_to_media = other.map_idx_to_media;
    // as clone(): a chunk whose data the store holds is shared without it; a copy never holds the pins
    for (auto & [idx, ref] : map_idx_to_media) {
        ref.embd_pin.reset();
        if (ref.full && !mtmd_input_chunk_is_placeholder(ref.get())) {
            server_tokens one;
            one.has_mtmd = true;
            one.push_back_placeholder(ref);
            ref = std::move(one.map_idx_to_media.begin()->second);
        }
    }
}

//
// tokenizer and input processing utils
//

bool json_is_array_of_numbers(const json & data) {
    if (data.is_array()) {
        for (const auto & e : data) {
            if (!e.is_number_integer()) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool json_is_array_of_mixed_numbers_strings(const json & data) {
    bool seen_string = false;
    bool seen_number = false;
    if (data.is_array()) {
        for (const auto & e : data) {
            seen_string |= e.is_string();
            seen_number |= e.is_number_integer();
            if (seen_number && seen_string) {
                return true;
            }
        }
    }
    return false;
}

bool json_is_array_and_contains_numbers(const json & data) {
    if (data.is_array()) {
        for (const auto & e : data) {
            if (e.is_number_integer()) {
                return true;
            }
        }
        return false;
    }
    return false;
}

json json_get_nested_values(const std::vector<std::string> & paths, const json & js) {
    json result = json::object();

    for (const std::string & path : paths) {
        json current = js;
        const auto keys = string_split<std::string>(path, /*separator*/ '/');
        bool valid_path = true;
        for (const std::string & k : keys) {
            if (valid_path && current.is_object() && current.contains(k)) {
                current = current[k];
            } else {
                valid_path = false;
            }
        }
        if (valid_path) {
            result[path] = current;
        }
    }
    return result;
}

llama_tokens tokenize_mixed(const llama_vocab * vocab, const json & json_prompt, bool add_special, bool parse_special) {
    // If `add_bos` is true, we only add BOS, when json_prompt is a string,
    // or the first element of the json_prompt array is a string.
    llama_tokens prompt_tokens;

    if (json_prompt.is_array()) {
        bool first = true;
        for (const auto & p : json_prompt) {
            if (p.is_string()) {
                auto s = p.template get<std::string>();

                llama_tokens p;
                if (first) {
                    p = common_tokenize(vocab, s, add_special, parse_special);
                    first = false;
                } else {
                    p = common_tokenize(vocab, s, false, parse_special);
                }

                prompt_tokens.insert(prompt_tokens.end(), p.begin(), p.end());
            } else {
                if (first) {
                    first = false;
                }

                prompt_tokens.push_back(p.template get<llama_token>());
            }
        }
    } else {
        auto s = json_prompt.template get<std::string>();
        prompt_tokens = common_tokenize(vocab, s, add_special, parse_special);
    }

    return prompt_tokens;
}

size_t validate_utf8(const std::string& text) {
    size_t len = text.size();
    if (len == 0) return 0;

    // Check the last few bytes to see if a multi-byte character is cut off
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        unsigned char c = text[len - i];
        // Check for start of a multi-byte sequence from the end
        if ((c & 0xE0) == 0xC0) {
            // 2-byte character start: 110xxxxx
            // Needs at least 2 bytes
            if (i < 2) return len - i;
        } else if ((c & 0xF0) == 0xE0) {
            // 3-byte character start: 1110xxxx
            // Needs at least 3 bytes
            if (i < 3) return len - i;
        } else if ((c & 0xF8) == 0xF0) {
            // 4-byte character start: 11110xxx
            // Needs at least 4 bytes
            if (i < 4) return len - i;
        }
    }

    // If no cut-off multi-byte character is found, return full length
    return len;
}

// [media-store] from_header: still images are read from their header only, their data is decoded into the media
// store by bind_media(); from_header[i] says which files were
static void load_mtmd_bitmaps(
        mtmd_context * mctx,
        const std::vector<raw_buffer> & files,
        const mtmd_helper_init_opt & init_opt,
        bool is_placeholder,
        mtmd::bitmaps & bitmaps,
        std::vector<mtmd_helper::video_ptr> & videos,
        std::vector<bool> * from_header = nullptr) {
    if (from_header) {
        from_header->assign(files.size(), false);
    }
    for (size_t i = 0; i < files.size(); i++) {
        const auto & file = files[i];
        if (from_header && !is_placeholder) {
            if (mtmd_bitmap * bmp = mtmd_helper_bitmap_init_placeholder_from_buf(file.data(), file.size())) {
                bitmaps.entries.emplace_back(bmp);
                (*from_header)[i] = true;
                continue;
            }
        }
        auto out = mtmd_helper_bitmap_init_from_buf(mctx, file.data(), file.size(), is_placeholder, init_opt);
        if (!out.bitmap) {
            throw std::runtime_error("Failed to load image or audio file");
        }
        bitmaps.entries.emplace_back(out.bitmap);
        if (out.video_ctx) {
            videos.emplace_back(out.video_ctx);
        }
    }
}

static server_tokens process_mtmd_prompt_impl(
        mtmd_context * mctx,
        const std::string & prompt,
        const std::vector<raw_buffer> & files,
        const mtmd_helper_init_opt & init_opt,
        bool is_placeholder,
        bool header) {
    // these will be freed upon going out of scope
    mtmd::bitmaps bitmaps;
    std::vector<mtmd_helper::video_ptr> videos;
    std::vector<bool> from_header;
    header = header && server_media_enabled() && !is_placeholder;
    load_mtmd_bitmaps(mctx, files, init_opt, is_placeholder, bitmaps, videos, header ? &from_header : nullptr);
    // process prompt
    std::vector<server_tokens> inputs;
    // multimodal
    mtmd_input_text inp_txt = {
        prompt.data(),
        prompt.size(),
        /* add_special */   true,
        /* parse_special */ true,
    };
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    auto bitmaps_c_ptr = bitmaps.c_ptr();
    int32_t tokenized = mtmd_tokenize(mctx,
                                      chunks.ptr.get(),
                                      &inp_txt,
                                      bitmaps_c_ptr.data(),
                                      bitmaps_c_ptr.size());
    if (tokenized != 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    auto result = server_tokens(chunks, true);
    if (!is_placeholder) {
        result.bind_media(mctx, files, from_header);
    }
    return result;
}

// [media-store] a chunk its header made that its decoded file does not match is tokenized again from the decoded
// files, the way it was before the store
template <typename F>
static auto media_tokenize_or_decode(F && run) -> decltype(run(true)) {
    if (server_media_enabled()) {
        try {
            return run(true);
        } catch (const server_media_mismatch & e) {
            SRV_WRN("[media-store] %s: tokenizing from the decoded files\n", e.what());
        } catch (const std::invalid_argument &) {
            throw;
        } catch (const server_media_gone &) {
            throw;
        } catch (const std::exception & e) {
            SRV_WRN("[media-store] tokenizing from the file headers failed (%s): tokenizing from the decoded files\n", e.what());
        }
    }
    return run(false);
}

server_tokens process_mtmd_prompt(
        mtmd_context * mctx,
        const std::string & prompt,
        const std::vector<raw_buffer> & files,
        const mtmd_helper_init_opt & init_opt,
        bool is_placeholder) {
    return media_tokenize_or_decode([&](bool header) {
        return process_mtmd_prompt_impl(mctx, prompt, files, init_opt, is_placeholder, header);
    });
}

// LLAMA_SERVER_TOKEN_CACHE_MIB=N: tokens of large chat prompt parts kept by their text (LRU, N MiB of text and ids).
// Each part is tokenized on its own, so a conversation's earlier messages come back unchanged each turn
namespace {
struct part_token_cache {
    struct entry {
        std::string  text;
        bool         special;
        llama_tokens tokens;
    };
    std::mutex                                                     mtx;
    std::list<entry>                                               lru;
    std::unordered_map<uint64_t, std::list<entry>::iterator>      map;
    size_t                                                         bytes = 0;
    size_t                                                         limit = 0;

    static size_t cost(const entry & e) { return e.text.size() + e.tokens.size()*sizeof(llama_token) + 64; }

    part_token_cache() {
        const char * env = getenv("LLAMA_SERVER_TOKEN_CACHE_MIB");
        limit = env ? (size_t) std::max(0LL, atoll(env)) << 20 : 0;
    }

    static part_token_cache & get() {
        static part_token_cache c;
        return c;
    }

    static uint64_t key(const std::string & text, bool special) {
        return std::hash<std::string>{}(text) ^ (special ? 0x9e3779b97f4a7c15ull : 0);
    }

    llama_tokens tokenize(const llama_vocab * vocab, const std::string & text, bool special) {
        if (limit == 0 || text.size() < 4096) {
            return common_tokenize(vocab, text, false, special);
        }
        const uint64_t k = key(text, special);
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = map.find(k);
            if (it != map.end() && it->second->special == special && it->second->text == text) {
                lru.splice(lru.begin(), lru, it->second);
                return it->second->tokens;
            }
        }
        llama_tokens tokens = common_tokenize(vocab, text, false, special);
        entry e { text, special, tokens };
        const size_t c = cost(e);
        if (c > limit / 4) {
            return tokens;
        }
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(k);
        if (it != map.end()) {
            bytes -= cost(*it->second);
            lru.erase(it->second);
            map.erase(it);
        }
        lru.push_front(std::move(e));
        map[k] = lru.begin();
        bytes += c;
        while (bytes > limit && !lru.empty()) {
            auto & last = lru.back();
            bytes -= cost(last);
            map.erase(key(last.text, last.special));
            lru.pop_back();
        }
        return tokens;
    }
};
}

bool token_cache_enabled() {
    return part_token_cache::get().limit > 0;
}

llama_tokens tokenize_part_cached(const llama_vocab * vocab, const std::string & text, bool parse_special) {
    return part_token_cache::get().tokenize(vocab, text, parse_special);
}

llama_tokens tokenize_chat_parts(const llama_vocab * vocab, const common_chat_prompt & prompt, std::vector<size_t> * part_ntok) {
    // BOS and EOS go around the whole sequence, not around each part (same as mtmd_tokenize)
    llama_tokens tokens;
    if (llama_vocab_get_add_bos(vocab)) {
        tokens.push_back(llama_vocab_bos(vocab));
    }
    if (part_ntok) {
        part_ntok->clear();
        part_ntok->reserve(prompt.parts.size());
    }
    for (const auto & part : prompt.parts) {
        auto tmp = tokenize_part_cached(vocab, part.text, /* parse_special */ !part.is_input());
        tokens.insert(tokens.end(), tmp.begin(), tmp.end());
        if (part_ntok) {
            part_ntok->push_back(tmp.size());
        }
    }
    if (llama_vocab_get_add_eos(vocab)) {
        tokens.push_back(llama_vocab_eos(vocab));
    }
    return tokens;
}

static server_tokens server_media_tokenize_prompt_impl(
        const llama_vocab * vocab, mtmd_context * mctx, const common_chat_prompt & prompt,
        const std::vector<raw_buffer> & files, const std::string & marker, const mtmd_helper_init_opt & init_opt,
        bool header) {
    struct segment {
        std::string text;
        bool        is_input;
        bool        is_media;
    };
    std::vector<segment> segs;
    for (const auto & part : prompt.parts) {
        size_t start = 0;
        if (!marker.empty()) {
            size_t pos;
            while ((pos = part.text.find(marker, start)) != std::string::npos) {
                if (pos > start) {
                    segs.push_back({ part.text.substr(start, pos - start), part.is_input(), false });
                }
                segs.push_back({ "", false, true });
                start = pos + marker.size();
            }
        }
        if (start < part.text.size()) {
            segs.push_back({ part.text.substr(start), part.is_input(), false });
        }
    }
    const size_t n_media = std::count_if(segs.begin(), segs.end(), [](const segment & s) { return s.is_media; });
    if (n_media != files.size()) {
        throw std::invalid_argument(string_format("number of media markers in the prompt (%zu) does not match number of media files (%zu)", n_media, files.size()));
    }
    if (files.empty()) {
        llama_tokens tokens;
        for (const auto & s : segs) {
            if (s.is_media) {
                continue;
            }
            auto tmp = tokenize_part_cached(vocab, s.text, !s.is_input);
            tokens.insert(tokens.end(), tmp.begin(), tmp.end());
        }
        return server_tokens(tokens, mctx != nullptr);
    }
    if (mctx == nullptr) {
        throw std::invalid_argument("media needs a projector");
    }
    mtmd::bitmaps bitmaps;
    std::vector<mtmd_helper::video_ptr> videos;
    std::vector<bool> from_header;
    header = header && server_media_enabled();
    load_mtmd_bitmaps(mctx, files, init_opt, /* is_placeholder */ false, bitmaps, videos,
                      header ? &from_header : nullptr);
    std::vector<mtmd_input_text> texts(segs.size());
    std::vector<mtmd_input_part> parts(segs.size());
    std::vector<const mtmd_input_part *> parts_ptr(segs.size());
    size_t i_bm = 0;
    for (size_t i = 0; i < segs.size(); i++) {
        if (segs[i].is_media) {
            parts[i] = { nullptr, bitmaps.entries[i_bm++].ptr.get() };
        } else {
            texts[i] = { segs[i].text.data(), segs[i].text.size(), /* add_special */ false, /* parse_special */ !segs[i].is_input };
            parts[i] = { &texts[i], nullptr };
        }
        parts_ptr[i] = &parts[i];
    }
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(mctx, chunks.ptr.get(), parts_ptr.data(), parts_ptr.size(), /* add_special */ false) != 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    server_tokens result(chunks, true);
    result.bind_media(mctx, files, from_header);
    return result;
}

server_tokens server_media_tokenize_prompt(
        const llama_vocab * vocab, mtmd_context * mctx, const common_chat_prompt & prompt,
        const std::vector<raw_buffer> & files, const std::string & marker, const mtmd_helper_init_opt & init_opt) {
    if (files.empty() || mctx == nullptr) {
        return server_media_tokenize_prompt_impl(vocab, mctx, prompt, files, marker, init_opt, false);
    }
    return media_tokenize_or_decode([&](bool header) {
        return server_media_tokenize_prompt_impl(vocab, mctx, prompt, files, marker, init_opt, header);
    });
}

bool tokenize_chat_text_only(const mtmd_context * mctx, const common_chat_session & session, const std::vector<raw_buffer> & files, bool chat_input_special) {
    (void) chat_input_special; // the whole prompt is then one part, still the text-only path
    if (mctx == nullptr) {
        return true;
    }
    return token_cache_enabled() && files.empty() && (session.media_marker().empty() ||
        std::none_of(session.prompt().parts.begin(), session.prompt().parts.end(), [&](const common_chat_prompt_part & p) {
            return p.text.find(session.media_marker()) != std::string::npos;
        }));
}

static server_tokens tokenize_chat_prompt_impl(
        const llama_vocab * vocab,
        mtmd_context * mctx,
        const common_chat_session & session,
        const std::vector<raw_buffer> & files,
        bool chat_input_special,
        const mtmd_helper_init_opt & init_opt,
        bool is_placeholder,
        bool header);

server_tokens tokenize_chat_prompt(
        const llama_vocab * vocab,
        mtmd_context * mctx,
        const common_chat_session & session,
        const std::vector<raw_buffer> & files,
        bool chat_input_special,
        const mtmd_helper_init_opt & init_opt,
        bool is_placeholder) {
    if (files.empty() || mctx == nullptr || is_placeholder) {
        return tokenize_chat_prompt_impl(vocab, mctx, session, files, chat_input_special, init_opt, is_placeholder, false);
    }
    return media_tokenize_or_decode([&](bool header) {
        return tokenize_chat_prompt_impl(vocab, mctx, session, files, chat_input_special, init_opt, is_placeholder, header);
    });
}

static server_tokens tokenize_chat_prompt_impl(
        const llama_vocab * vocab,
        mtmd_context * mctx,
        const common_chat_session & session,
        const std::vector<raw_buffer> & files,
        bool chat_input_special,
        const mtmd_helper_init_opt & init_opt,
        bool is_placeholder,
        bool header) {
    // with chat_input_special, the whole prompt is one template part
    const common_chat_prompt prompt = chat_input_special ? common_chat_prompt(session.prompt().str()) : session.prompt();

    // a prompt without media tokenizes the same with or without a projector: one text chunk, BOS/EOS around it
    const bool text_only = mctx == nullptr || (token_cache_enabled() && files.empty() && (session.media_marker().empty() ||
        std::none_of(prompt.parts.begin(), prompt.parts.end(), [&](const common_chat_prompt_part & p) {
            return p.text.find(session.media_marker()) != std::string::npos;
        })));
    if (text_only) {
        return server_tokens(tokenize_chat_parts(vocab, prompt), mctx != nullptr);
    }

    // the marker is new for each request, so user text cannot contain it
    // search the text of every part: jinja ops like replace() or join() can drop COMMON_CHAT_MARK_MEDIA but keep the marker text
    struct segment {
        std::string text;
        bool        is_input;
        bool        is_media;
    };
    std::vector<segment> segs;
    const std::string & marker = session.media_marker();
    for (const auto & part : prompt.parts) {
        size_t start = 0;
        if (!marker.empty()) {
            size_t pos;
            while ((pos = part.text.find(marker, start)) != std::string::npos) {
                if (pos > start) {
                    segs.push_back({ part.text.substr(start, pos - start), part.is_input(), false });
                }
                segs.push_back({ "", false, true });
                start = pos + marker.size();
            }
        }
        if (start < part.text.size()) {
            segs.push_back({ part.text.substr(start), part.is_input(), false });
        }
    }

    const size_t n_media = std::count_if(segs.begin(), segs.end(), [](const segment & s) { return s.is_media; });
    if (n_media != files.size()) {
        throw std::invalid_argument(string_format("number of media markers in the prompt (%zu) does not match number of media files (%zu)", n_media, files.size()));
    }

    // these will be freed upon going out of scope
    mtmd::bitmaps bitmaps;
    std::vector<mtmd_helper::video_ptr> videos;
    std::vector<bool> from_header;
    header = header && server_media_enabled() && !is_placeholder;
    load_mtmd_bitmaps(mctx, files, init_opt, is_placeholder, bitmaps, videos, header ? &from_header : nullptr);

    std::vector<mtmd_input_text> texts(segs.size());
    std::vector<mtmd_input_part> parts(segs.size());
    std::vector<const mtmd_input_part *> parts_ptr(segs.size());
    size_t i_bm = 0;
    for (size_t i = 0; i < segs.size(); i++) {
        if (segs[i].is_media) {
            parts[i] = { nullptr, bitmaps.entries[i_bm++].ptr.get() };
        } else {
            texts[i] = { segs[i].text.data(), segs[i].text.size(), /* add_special */ false, /* parse_special */ !segs[i].is_input };
            parts[i] = { &texts[i], nullptr };
        }
        parts_ptr[i] = &parts[i];
    }

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(mctx, chunks.ptr.get(), parts_ptr.data(), parts_ptr.size(), /* add_special */ true) != 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    server_tokens result(chunks, true);
    if (!is_placeholder) {
        result.bind_media(mctx, files, from_header);
    }
    return result;
}

/**
 * tokenize a single input "prompt" object
 * use tokenize_input_prompts() if the input could be an array.
 * this supports these cases:
 * - "prompt": "string"
 * - "prompt": [12, 34, 56]
 * - "prompt": [12, 34, "string", 56, 78]
 * - "prompt": { "prompt_string": "string", "multimodal_data": [ "base64" ] }
 */
server_tokens tokenize_input_subprompt(const llama_vocab * vocab, mtmd_context * mctx, const json & json_prompt, bool add_special, bool parse_special, const mtmd_helper_init_opt & init_opt) {
    constexpr char JSON_STRING_PROMPT_KEY[] = "prompt_string";
    constexpr char JSON_MTMD_DATA_KEY[] = "multimodal_data";
    const bool has_mtmd = mctx != nullptr;
    if (json_prompt.is_string() || json_is_array_of_mixed_numbers_strings(json_prompt)) {
        // string or mixed
        llama_tokens tmp = tokenize_mixed(vocab, json_prompt, add_special, parse_special);
        return server_tokens(tmp, false);
    } else if (json_is_array_of_numbers(json_prompt)) {
        // array of tokens
        llama_tokens tmp = json_prompt.get<llama_tokens>();
        return server_tokens(tmp, false);
    } else if (json_prompt.contains(JSON_STRING_PROMPT_KEY)) {
        // JSON object with prompt key.
        if (json_prompt.contains(JSON_MTMD_DATA_KEY)) {
            if (!has_mtmd)
                throw std::runtime_error("Multimodal data provided, but model does not support multimodal requests.");

            // JSON object with prompt and multimodal key.
            std::vector<raw_buffer> files;
            for (const auto & entry : json_prompt.at(JSON_MTMD_DATA_KEY)) {
                files.push_back(base64_decode(entry));
            }
            return process_mtmd_prompt(mctx, json_prompt.at(JSON_STRING_PROMPT_KEY), files, init_opt);
        } else {
            // Not multimodal, but contains a subobject.
            llama_tokens tmp = tokenize_mixed(vocab, json_prompt.at(JSON_STRING_PROMPT_KEY), add_special, parse_special);
            return server_tokens(tmp, false);
        }
   } else {
       throw std::invalid_argument("\"prompt\" elements must be a string, a list of tokens, a JSON object containing a prompt string, or a list of mixed strings & tokens.");
   }
}

std::vector<server_tokens> tokenize_input_prompts(const llama_vocab * vocab, mtmd_context * mctx, const json & json_prompt, bool add_special, bool parse_special, const mtmd_helper_init_opt & init_opt) {
    std::vector<server_tokens> result;
    if (json_prompt.is_array() && !json_is_array_and_contains_numbers(json_prompt)) {
        result.reserve(json_prompt.size());
        for (const auto & p : json_prompt) {
            result.push_back(tokenize_input_subprompt(vocab, mctx, p, add_special, parse_special, init_opt));
        }
    } else {
        result.push_back(tokenize_input_subprompt(vocab, mctx, json_prompt, add_special, parse_special, init_opt));
    }
    if (result.empty()) {
        throw std::invalid_argument("\"prompt\" must not be empty");
    }
    return result;
}

//
// OAI utils
//

// used by /completions endpoint
json oaicompat_completion_params_parse(const json & body) {
    json llama_params;

    if (!body.contains("prompt")) {
        throw std::runtime_error("\"prompt\" is required");
    }

    // Handle "stop" field
    if (body.contains("stop") && body.at("stop").is_string()) {
        llama_params["stop"] = json::array({body.at("stop").get<std::string>()});
    } else {
        llama_params["stop"] = json_value(body, "stop", json::array());
    }

    // Handle "echo" field
    if (json_value(body, "echo", false)) {
        throw std::runtime_error("Only no echo is supported");
    }

    // Params supported by OAI but unsupported by llama.cpp
    static const std::vector<std::string> unsupported_params { "best_of", "suffix" };
    for (const auto & param : unsupported_params) {
        if (body.contains(param)) {
            throw std::runtime_error("Unsupported param: " + param);
        }
    }

    // Copy remaining properties to llama_params
    for (const auto & item : body.items()) {
        // Exception: if "n_predict" is present, we overwrite the value specified earlier by "max_tokens"
        if (!llama_params.contains(item.key()) || item.key() == "n_predict") {
            llama_params[item.key()] = item.value();
        }
    }

    return llama_params;
}

// url can be
// - http(s):// for remote files
// - file:// for local files (only allowed if media_path is set)
// - data: for base64 encoded data with uri scheme (e.g. data:image/png;base64,...)
// - raw base64 encoded data
static bool ipv4_is_public(const unsigned char * b) {
    return !(b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 // this network, private, loopback, multicast, reserved
        || (b[0] == 100 && (b[1] & 0xc0) == 64)                    // 100.64.0.0/10 CGNAT
        || (b[0] == 169 && b[1] == 254)                            // link-local, cloud metadata
        || (b[0] == 172 && (b[1] & 0xf0) == 16)                    // 172.16.0.0/12
        || (b[0] == 192 && b[1] == 168)                            // 192.168.0.0/16
        || (b[0] == 192 && b[1] == 0 && b[2] == 0)                 // 192.0.0.0/24
        || (b[0] == 198 && (b[1] & 0xfe) == 18));                  // 198.18.0.0/15
}

bool server_addr_is_public(const std::string & addr) {
    unsigned char b[16];
    if (inet_pton(AF_INET, addr.c_str(), b) == 1) {
        return ipv4_is_public(b);
    }
    if (inet_pton(AF_INET6, addr.c_str(), b) != 1) {
        return false; // e.g. scoped address "fe80::1%eth0"
    }
    static const unsigned char v4_mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    static const unsigned char nat64[12]     = {0, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0};
    static const unsigned char zero[12]      = {};
    if (memcmp(b, v4_mapped, 12) == 0 || memcmp(b, nat64, 12) == 0) {
        return ipv4_is_public(b + 12);
    }
    return memcmp(b, zero, 12) != 0                 // ::/96: unspecified, loopback, IPv4-compatible
        && (b[0] & 0xfe) != 0xfc                    // fc00::/7 unique local
        && !(b[0] == 0xfe && (b[1] & 0x80) == 0x80) // fe80::/10 link-local, fec0::/10 site-local
        && b[0] != 0xff;                            // multicast
}

std::string server_resolve_public_addr(const std::string & host, bool allow_private) {
    std::vector<std::string> addrs;
    httplib::hosted_at(host, addrs);
    if (addrs.empty()) {
        throw std::invalid_argument("cannot resolve host: " + host);
    }
    for (const auto & addr : addrs) {
        if (!allow_private && !server_addr_is_public(addr)) {
            throw std::invalid_argument("host is not a public address: " + host);
        }
    }
    return addrs[0];
}

void handle_media(
        std::vector<raw_buffer> & out_files,
        const std::string & url,
        const std::string & media_path,
        bool allow_private_urls) {
    if (!media_path.empty()) {
        // should already be enforced by arg.cpp, but checking just in case
        GGML_ASSERT(media_path.back() == DIRECTORY_SEPARATOR);
    }

    if (string_starts_with(url, "http")) {
        // download remote image
        // TODO @ngxson : maybe make these params configurable
        common_remote_params params;
        params.max_size = 1024 * 1024 * 10; // 10MB
        params.timeout  = 10; // seconds
        params.resolve_host = [allow_private_urls](const std::string & host) {
            return server_resolve_public_addr(host, allow_private_urls);
        };
        SRV_INF("downloading image from '%s'\n", url.c_str());
        auto res = common_remote_get_content(url, params);
        if (200 <= res.first && res.first < 300) {
            SRV_INF("downloaded %zu bytes\n", res.second.size());
            raw_buffer data;
            data.insert(data.end(), res.second.begin(), res.second.end());
            out_files.push_back(data);
        } else {
            throw std::runtime_error("Failed to download image");
        }

    } else if (string_starts_with(url, "file://")) {
        if (media_path.empty()) {
            throw std::invalid_argument("file:// URLs are not allowed unless --media-path is specified");
        }
        // load local image file
        std::string file_path = url.substr(7); // remove "file://"
        raw_buffer data;
        if (!fs_validate_filename(file_path, true)) {
            throw std::invalid_argument("file path is not allowed: " + file_path);
        }
        SRV_INF("loading image from local file '%s'\n", (media_path + file_path).c_str());
        std::ifstream file(media_path + file_path, std::ios::binary);
        if (!file) {
            throw std::invalid_argument("file does not exist or cannot be opened: " + file_path);
        }
        data.assign((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        out_files.push_back(data);

    } else if (string_starts_with(url, "data:")) {
        // try to decode base64 image, video, or audio
        std::vector<std::string> parts = string_split<std::string>(url, /*separator*/ ',');
        if (parts.size() != 2) {
            throw std::invalid_argument("Invalid uri-encoded base64 value");
        } else if (!string_starts_with(parts[0], "data:image/")
                && !string_starts_with(parts[0], "data:video/")
                && !string_starts_with(parts[0], "data:audio/")) {
            throw std::invalid_argument("Invalid uri format: " + parts[0]);
        } else if (!string_ends_with(parts[0], "base64")) {
            throw std::invalid_argument("uri must be base64 encoded");
        } else {
            auto base64_data = parts[1];
            auto decoded_data = base64_decode(base64_data);
            out_files.push_back(decoded_data);
        }

    } else {
        // try as raw base64 string
        auto decoded_data = base64_decode(url);
        if (decoded_data.empty()) {
            throw std::runtime_error("Invalid base64 value");
        }
        out_files.push_back(decoded_data);
    }
}
// load media files from an OAI content array, then replace each media part with a media marker text part
static void oaicompat_content_load_media(json & content, const server_chat_params & opt, std::vector<raw_buffer> & out_files, const std::string & marker, bool allow_media_marker_parts = false) {
    for (auto & p : content) {
        std::string type = json_value(p, "type", std::string());
        if (type == "media_marker" && allow_media_marker_parts) {
            // the caller already put the file in out_files
            p["text"] = marker;

        } else if (type == "image_url") {
            if (!opt.allow_image) {
                throw std::runtime_error("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            }

            json image_url = json_value(p, "image_url", json::object());
            std::string url = json_value(image_url, "url", std::string());
            handle_media(out_files, url, opt.media_path, opt.media_allow_private_urls);

            p["type"] = "media_marker";
            p["text"] = marker;
            p.erase("image_url");

        } else if (type == "input_audio") {
            if (!opt.allow_audio) {
                throw std::runtime_error("audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            }

            // note: don't need to validate "format", it's redundant
            json input_audio = json_value(p, "input_audio", json::object());
            std::string url  = json_value(input_audio, "data",
                                    json_value(input_audio, "url", std::string()));
            handle_media(out_files, url, opt.media_path, opt.media_allow_private_urls);

            p["type"] = "media_marker";
            p["text"] = marker;
            p.erase("input_audio");

        } else if (type == "input_video" || type == "video_url") {
            if (!opt.allow_video) {
                throw std::runtime_error("video input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            }

            // accept the OpenAI-style "video_url" key as an alias of "input_video"
            json input_video = json_value(p, type, json::object());
            std::string url  = json_value(input_video, "data",
                                    json_value(input_video, "url", std::string()));
            handle_media(out_files, url, opt.media_path, opt.media_allow_private_urls);

            p["type"] = "media_marker";
            p["text"] = marker;
            p.erase("input_video");
            p.erase("video_url");

        } else if (type != "text" && type != "tool_reference") {
            throw std::invalid_argument("unsupported content[].type");
        }
    }
}

server_tokens tokenize_oai_content_array(const llama_vocab * vocab, mtmd_context * mctx, const server_chat_params & opt, json content, bool add_special, bool parse_special, const mtmd_helper_init_opt & init_opt) {
    if (!content.is_array()) {
        throw std::invalid_argument("\"content\" must be an array");
    }

    std::vector<raw_buffer> files;
    oaicompat_content_load_media(content, opt, files, get_media_marker());

    std::string prompt;
    for (const auto & p : content) {
        prompt += json_value(p, "text", std::string());
    }

    if (files.empty()) {
        return server_tokens(common_tokenize(vocab, prompt, add_special, parse_special), false);
    }

    return process_mtmd_prompt(mctx, prompt, files, init_opt);
}

// used by /chat/completions endpoint
json oaicompat_chat_params_parse(
    const llama_vocab * vocab,
    json & body, /* openai api json semantics */
    const server_chat_params & opt,
    std::vector<raw_buffer> & out_files,
    common_chat_session & out_session,
    bool allow_media_marker_parts,
    int  message_spans)
{
    json llama_params;

    auto tools = json_value(body, "tools", json());
    auto has_tools = tools.is_array() && !tools.empty();
    auto stream = json_value(body, "stream", false);
    auto tool_choice = json_value(body, "tool_choice", json("auto"));

    if (!opt.use_jinja) {
        if (has_tools) {
            throw std::runtime_error("tools param requires --jinja flag");
        }
        if (tool_choice != "auto") {
            throw std::runtime_error("tool_choice param requires --jinja flag");
        }
    }

    // Handle "stop" field
    if (body.contains("stop") && body.at("stop").is_string()) {
        llama_params["stop"] = json::array({body.at("stop").get<std::string>()});
    } else {
        llama_params["stop"] = json_value(body, "stop", json::array());
    }

    auto json_schema = json_value(body, "json_schema", json());
    auto grammar = json_value(body, "grammar", std::string());
    if (!json_schema.is_null() && !grammar.empty()) {
        throw std::runtime_error("Cannot use both json_schema and grammar");
    }

    // Handle "response_format" field
    if (body.contains("response_format")) {
        json response_format      = json_value(body, "response_format", json::object());
        std::string response_type = json_value(response_format, "type", std::string());
        if (response_type == "json_object") {
            if (response_format.contains("schema") || json_schema.empty()) {
                json_schema = json_value(response_format, "schema", json::object());
            }
        } else if (response_type == "json_schema") {
            if (response_format.contains("json_schema")) {
                auto schema_wrapper = json_value(response_format, "json_schema", json::object());
                json_schema = json_value(schema_wrapper, "schema", json::object());
            } else {
                json_schema = json_value(response_format, "schema", json::object());
            }
        } else if (!response_type.empty() && response_type != "text") {
            throw std::invalid_argument("response_format type must be one of \"text\", \"json_object\" or \"json_schema\", but got: " + response_type);
        }
    }

    // fall back to --json-schema if the request doesn't overwrite it
    bool use_tools = has_tools && tool_choice != "none";
    if (!opt.json_schema.empty() && !use_tools && json_schema.is_null() && grammar.empty() && !body.contains("response_format")) {
        json_schema = json::parse(opt.json_schema);
    }

    // an absent or empty schema means any object
    if (json_schema.is_object() && json_schema.empty()) {
        json_schema["type"] = "object";
    }

    // get input files
    if (!body.contains("messages")) {
        throw std::invalid_argument("'messages' is required");
    }
    json & messages = body.at("messages");
    if (!messages.is_array()) {
        throw std::invalid_argument("Expected 'messages' to be an array");
    }
    // new marker for each request, so the user cannot type it in the message text
    const std::string media_marker = get_media_marker(false);
    for (auto & msg : messages) {
        std::string role = json_value(msg, "role", std::string());
        if (role != "assistant" && !msg.contains("content")) {
            throw std::invalid_argument("All non-assistant messages must contain 'content'");
        }
        if (role == "assistant") {
            if (!msg.contains("content") && !msg.contains("tool_calls")) {
                throw std::invalid_argument("Assistant message must contain either 'content' or 'tool_calls'!");
            }
            if (!msg.contains("content")) {
                continue; // avoid errors with no content
            }
        }
        json & content = msg.at("content");
        if (content.is_string() || content.is_null()) {
            continue;
        }

        if (!content.is_array()) {
            throw std::invalid_argument("Expected 'content' to be a string or an array");
        }

        oaicompat_content_load_media(content, opt, out_files, media_marker, allow_media_marker_parts);
    }

    auto caps = common_chat_templates_get_caps(opt.tmpls.get());

    common_chat_templates_inputs inputs;
    inputs.messages               = common_chat_msgs_parse_oaicompat(messages);
    inputs.tools                  = common_chat_tools_parse_oaicompat(tools);
    inputs.tool_choice            = common_chat_tool_choice_parse_oaicompat(tool_choice, inputs.tools);
    inputs.prompt_hints           = json_value(body, "prompt_hints", opt.prompt_hints);
    inputs.json_schema            = json_schema.is_null() ? "" : json_schema.dump();
    inputs.grammar                = grammar;
    inputs.use_jinja              = opt.use_jinja;
    inputs.parallel_tool_calls    = json_value(body, "parallel_tool_calls", caps.at("supports_parallel_tool_calls").get<bool>());
    inputs.add_generation_prompt  = json_value(body, "add_generation_prompt", true);
    inputs.continue_final_message = body.contains("continue_final_message") ?
        common_chat_continuation_parse(body.at("continue_final_message")) :
        COMMON_CHAT_CONTINUATION_NONE;
    if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_NONE && opt.prefill_assistant
        && !inputs.messages.empty() && inputs.messages.back().role == "assistant") {
        if (inputs.messages.size() >= 2 && inputs.messages[inputs.messages.size() - 2].role == "assistant") {
            throw std::invalid_argument("Cannot have 2 or more assistant messages at the end of the list.");
        }
        inputs.continue_final_message = COMMON_CHAT_CONTINUATION_AUTO;
        inputs.add_generation_prompt  = false;
    }
    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && inputs.add_generation_prompt) {
        throw std::invalid_argument("Cannot set both add_generation_prompt and continue_final_message to true.");
    }
    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE
        && !inputs.messages.empty()
        && inputs.messages.back().role == "assistant"
        && !inputs.messages.back().tool_calls.empty()) {
        throw std::invalid_argument("Cannot continue an assistant message that contains tool calls.");
    }
    inputs.reasoning_format = opt.reasoning_format;
    if (body.contains("reasoning_format")) {
        inputs.reasoning_format = common_reasoning_format_from_name(body.at("reasoning_format").get<std::string>());
    }
    inputs.enable_thinking = opt.enable_thinking;
    inputs.tool_grammar_lazy = opt.tool_grammar_lazy;
    inputs.tool_none_strip = opt.tool_none_strip;
    if (!inputs.tools.empty() && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
        if (body.contains("grammar")) {
            throw std::invalid_argument("Cannot use custom grammar constraints with tools.");
        }
        if (!json_schema.is_null()) {
            // only a few models natively support response_format and tools, but none have support yet
            throw std::invalid_argument("Cannot use response_format or json_schema with tools.");
        }
    }

    // merge the template args provided from command line with the args provided in the user request
    auto chat_template_kwargs_object = json_value(body, "chat_template_kwargs", json::object());
    inputs.chat_template_kwargs = opt.chat_template_kwargs;
    for (const auto & item : chat_template_kwargs_object.items()) {
        inputs.chat_template_kwargs[item.key()] = item.value().dump();
    }

    // parse the "enable_thinking" kwarg to override the default value
    auto enable_thinking_kwarg = json_value(inputs.chat_template_kwargs, "enable_thinking", std::string(""));
    if (enable_thinking_kwarg == "true") {
        inputs.enable_thinking = true;
    } else if (enable_thinking_kwarg == "false") {
        inputs.enable_thinking = false;
    } else if (!enable_thinking_kwarg.empty() && enable_thinking_kwarg[0] == '"') {
        throw std::invalid_argument("invalid type for \"enable_thinking\" (expected boolean, got string)");
    }

    // Parse the OAI "reasoning_effort" field; "none" (or "off") disables reasoning.
    if (body.contains("reasoning_effort")) {
        auto reasoning_effort = json_value(body, "reasoning_effort", std::string(""));
        const auto levels = caps.at("reasoning_effort_levels").get<std::vector<std::string>>();
        if (reasoning_effort == "none" || reasoning_effort == "off") {
            inputs.enable_thinking = false;
            // Some models use reasoning_effort = none and some throw an exception, so check the model's list of effort levels first
            if (std::find(levels.begin(), levels.end(), reasoning_effort) != levels.end()) {
                inputs.chat_template_kwargs["reasoning_effort"] = json(reasoning_effort).dump();
            } else {
                inputs.chat_template_kwargs.erase("reasoning_effort");
            }
        } else if (!reasoning_effort.empty()) {
            const auto rejected = caps.at("reasoning_effort_rejected").get<std::vector<std::string>>();
            if (std::find(rejected.begin(), rejected.end(), reasoning_effort) != rejected.end()) {
                throw std::invalid_argument("reasoning_effort \"" + reasoning_effort + "\" is not supported by the chat template, supported levels: " + string_join(levels, ", "));
            }
            inputs.chat_template_kwargs["reasoning_effort"] = json(reasoning_effort).dump();
        }
    }

    inputs.force_pure_content = opt.force_pure_content;

    // Apply chat template to the list of messages
    common_chat_session_params session_params;
    session_params.echo = json_value(body, "echo", false);
    session_params.media_marker = media_marker;
    session_params.message_spans          = message_spans != 0;
    session_params.message_spans_deferred = message_spans == 2;
    out_session = common_chat_session(opt.tmpls.get(), vocab, inputs, session_params);

    llama_params["prompt"] = out_session.prompt().str();

    // Reasoning budget: pass parameters through to sampling layer
    {
        int reasoning_budget = json_value(body, "reasoning_budget_tokens",
                               json_value(body, "thinking_budget_tokens", -1));
        if (reasoning_budget == -1) {
            reasoning_budget = opt.reasoning_budget;
        }

        if (!out_session.thinking_end_tags().empty()) {
            llama_params["reasoning_budget_tokens"] = reasoning_budget;
            llama_params["reasoning_budget_start_tag"] = out_session.thinking_start_tag();
            llama_params["reasoning_budget_end_tags"] = out_session.thinking_end_tags();
            llama_params["reasoning_budget_message"] = json_value(body, "reasoning_budget_message", opt.reasoning_budget_message);
            llama_params["reasoning_control"] = json_value(body, "reasoning_control", false);
        }
    }

    // [mode-defaults] LLAMA_SERVER_MODE_DEFAULTS=1: sampling the request leaves unset follows the thinking mode
    // (Qwen's published sets: thinking 1.0/0.95/20/0, non-thinking 0.7/0.8/20/1.5). Templates without thinking
    // are left alone. Idea from Ciru CROWN 268d101216cf.
    static const bool mode_defaults = [] {
        const char * e = std::getenv("LLAMA_SERVER_MODE_DEFAULTS");
        return e != nullptr && std::atoi(e) > 0;
    }();
    if (mode_defaults && !out_session.thinking_end_tags().empty()) {
        const bool think = inputs.enable_thinking;
        const std::pair<const char *, double> defaults[] = {
            { "temperature",      think ? 1.0  : 0.7 },
            { "top_p",            think ? 0.95 : 0.8 },
            { "top_k",            20.0               },
            { "presence_penalty", think ? 0.0  : 1.5 },
        };
        for (const auto & [key, value] : defaults) {
            if (!body.contains(key)) {
                if (std::string(key) == "top_k") {
                    llama_params[key] = (int) value;
                } else {
                    llama_params[key] = value;
                }
            }
        }
    }

    // Handle "logprobs" field
    // TODO: The response format of this option is not yet OAI-compatible, but seems like no one really using it; We may need to fix it in the future
    if (json_value(body, "logprobs", false)) {
        if (has_tools && stream) {
            throw std::invalid_argument("logprobs is not supported with tools + stream");
        }
        llama_params["n_probs"] = json_value(body, "top_logprobs", 20);
    } else if (body.contains("top_logprobs") && !body.at("top_logprobs").is_null()) {
        throw std::invalid_argument("top_logprobs requires logprobs to be set to true");
    }

    // Copy remaining properties to llama_params
    // This allows user to use llama.cpp-specific params like "mirostat", ... via OAI endpoint.
    // See "launch_slot_with_task()" for a complete list of params supported by llama.cpp
    for (const auto & item : body.items()) {
        // Exception: if "n_predict" is present, we overwrite the value specified earlier by "max_tokens"
        if (!llama_params.contains(item.key()) || item.key() == "n_predict") {
            llama_params[item.key()] = item.value();
        }
    }

    // the session owns these, the server applies them with server_task::apply_chat_session()
    for (const char * key : { "grammar_lazy", "grammar_triggers", "preserved_tokens" }) {
        llama_params.erase(key);
    }
    if (!out_session.grammar().empty()) {
        llama_params.erase("grammar");
        llama_params.erase("json_schema");
    }

    return llama_params;
}

std::vector<size_t> tokens_byte_offsets(const llama_vocab * vocab, const llama_tokens & tokens, const std::string & text) {
    // end of piece if it is at text[pos], else npos; the tokenizer can lowercase the text
    auto match = [&](const std::string & piece, size_t pos) -> size_t {
        if (pos > text.size() || piece.size() > text.size() - pos) {
            return std::string::npos;
        }
        for (size_t i = 0; i < piece.size(); i++) {
            if (std::tolower((unsigned char) piece[i]) != std::tolower((unsigned char) text[pos + i])) {
                return std::string::npos;
            }
        }
        return pos + piece.size();
    };

    std::vector<size_t> res;
    res.reserve(tokens.size() + 1);

    size_t pos = 0;
    for (const llama_token tok : tokens) {
        size_t start = pos;
        size_t end   = match(common_token_to_piece(vocab, tok, true), pos);
        if (end == std::string::npos) {
            // BOS / EOS have an empty piece; the tokenizer can add or drop spaces
            std::string piece = common_token_to_piece(vocab, tok, false);
            const size_t n_space = piece.find_first_not_of(' ');
            piece = n_space == std::string::npos ? "" : piece.substr(n_space);
            if (!piece.empty()) {
                start = std::min(text.find_first_not_of(" \t\r\n", pos), text.size());
            }
            end = match(piece, start);
        }
        if (end == std::string::npos) {
            throw std::invalid_argument("cannot map byte offsets to the tokens of this model, use token positions instead");
        }
        res.push_back(start);
        pos = end;
    }
    res.push_back(text.size());

    return res;
}

void parse_pool_groups(
        const json & groups,
        size_t n_tokens,
        const std::vector<size_t> * byte_offsets,
        size_t n_spans_max,
        std::vector<int32_t> & out_span,
        std::vector<std::vector<int32_t>> & out_groups) {
    if (!groups.is_array() || groups.empty()) {
        throw std::invalid_argument("\"pool_groups\" must be a non-empty array of groups");
    }

    // [start, end) token ranges of each group
    std::vector<std::vector<std::pair<size_t, size_t>>> ranges;
    for (const auto & group : groups) {
        if (!group.is_array() || group.empty()) {
            throw std::invalid_argument("each group of \"pool_groups\" must be a non-empty array of [start, end) ranges");
        }
        auto & cur = ranges.emplace_back();
        for (const auto & range : group) {
            if (!range.is_array() || range.size() != 2 || !range[0].is_number_integer() || !range[1].is_number_integer() ||
                range[0].get<int64_t>() < 0 || range[1].get<int64_t>() < 0) {
                throw std::invalid_argument("each range of \"pool_groups\" must be [start, end) with start, end >= 0");
            }
            size_t start = range[0].get<int64_t>();
            size_t end   = range[1].get<int64_t>();
            const size_t n_max = byte_offsets ? byte_offsets->back() : n_tokens;
            if (start >= end || end > n_max) {
                throw std::invalid_argument(string_format("invalid range [%zu, %zu) in \"pool_groups\", it must be inside [0, %zu) and not empty", start, end, n_max));
            }
            if (byte_offsets) {
                // the tokens that overlap the byte range
                const auto & off = *byte_offsets;
                size_t t0 = n_tokens;
                for (size_t i = 0; i < n_tokens; i++) {
                    if (off[i] < off[i + 1] && off[i] <= start) {
                        t0 = i;
                    }
                }
                size_t t1 = t0;
                while (t1 < n_tokens && off[t1] < end) {
                    t1++;
                }
                if (t0 >= t1) {
                    throw std::invalid_argument(string_format("byte range [%zu, %zu) in \"pool_groups\" has no token", start, end));
                }
                start = t0;
                end   = t1;
            }
            cur.emplace_back(start, end);
        }
    }

    // cut at every range bound, each piece inside a range is one span
    std::vector<bool> bound(n_tokens + 1, false);
    std::vector<bool> used(n_tokens, false);
    for (const auto & group : ranges) {
        for (const auto & [start, end] : group) {
            bound[start] = bound[end] = true;
            std::fill(used.begin() + start, used.begin() + end, true);
        }
    }

    out_span.assign(n_tokens, 0);
    int32_t n_spans = 0;
    for (size_t i = 0; i < n_tokens; i++) {
        if (used[i]) {
            n_spans += bound[i] || i == 0 || !used[i - 1];
            out_span[i] = n_spans;
        }
    }
    if ((size_t) n_spans > n_spans_max) {
        throw std::invalid_argument(string_format("\"pool_groups\" is cut into %d spans, the max is %zu", n_spans, n_spans_max));
    }

    out_groups.clear();
    for (const auto & group : ranges) {
        std::set<int32_t> ids;
        for (const auto & [start, end] : group) {
            for (size_t i = start; i < end; i++) {
                ids.insert(out_span[i]);
            }
        }
        out_groups.emplace_back(ids.begin(), ids.end());
    }
}

json format_embeddings_response_oaicompat(
        const json & request,
        const std::string & model_name,
        const json & embeddings,
        bool use_base64) {
    json data = json::array();
    int32_t n_tokens = 0;
    int i = 0;
    for (const auto & elem : embeddings) {
        json embedding_obj;

        if (use_base64) {
            const auto& vec = json_value(elem, "embedding", json::array()).get<std::vector<float>>();
            const char* data_ptr = reinterpret_cast<const char*>(vec.data());
            size_t data_size = vec.size() * sizeof(float);
            embedding_obj = {
                {"embedding", base64::encode(data_ptr, data_size)},
                {"index", i++},
                {"object", "embedding"},
                {"encoding_format", "base64"}
            };
        } else {
            embedding_obj = {
                {"embedding", json_value(elem, "embedding", json::array())},
                {"index", i++},
                {"object", "embedding"}
            };
        }
        data.push_back(embedding_obj);

        n_tokens += json_value(elem, "tokens_evaluated", 0);
    }

    json res = json {
        {"model", json_value(request, "model", model_name)},
        {"object", "list"},
        {"usage", json {
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"data", data}
    };

    return res;
}

json format_response_rerank(
        const json & request,
        const std::string & model_name,
        const json & ranks,
        bool is_tei_format,
        std::vector<std::string> & texts,
        int top_n) {
    int32_t n_tokens = 0;
    bool return_text = is_tei_format && json_value(request, "return_text", false);
    std::vector<json> elements; // Temporary vector to hold unsorted elements
    std::string score_label = is_tei_format ? "score" : "relevance_score";
    for (const auto & rank : ranks) {
        int index = json_value(rank, "index", 0);
        json elem = json{
            {"index", index},
            {score_label, json_value(rank, "score", 0.0)},
        };
        n_tokens += json_value(rank, "tokens_evaluated", 0);
        if (return_text) {
            elem["text"] = std::move(texts[index]);
        }
        elements.push_back(elem);
    }

    std::sort(elements.begin(), elements.end(), [score_label](const json& a, const json& b) {
        return json_value(a, score_label, 0.0) > json_value(b, score_label, 0.0);
    });

    elements.resize(std::min(top_n, (int)elements.size()));
    json results = elements;

    if (is_tei_format) return results;

    json res = json{
        {"model", json_value(request, "model", model_name)},
        {"object", "list"},
        {"usage", json{
            {"prompt_tokens", n_tokens},
            {"total_tokens", n_tokens}
        }},
        {"results", results}
    };

    return res;
}


//
// other utils
//

std::vector<llama_token_data> get_token_probabilities(llama_context * ctx, int idx, size_t n_top) {
    std::vector<llama_token_data> cur;

    const auto * logits = llama_get_logits_ith(ctx, idx);
    const llama_token * sampled_ids = llama_get_sampled_candidates_ith(ctx, idx);

    const int n_logits = llama_get_sampled_logits_count_ith(ctx, idx);

    cur.resize(n_logits);
    if (sampled_ids) {
        for (int i = 0; i < n_logits; i++) {
            cur[i] = llama_token_data{sampled_ids[i], logits[i], 0.0f};
        }
    } else {
        for (llama_token token_id = 0; token_id < n_logits; token_id++) {
            cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
        }
    }

    // sort tokens by logits (partial: only the leading `n_top` need ordering)
    if (n_top > cur.size()) {
        n_top = cur.size();
    }
    if (n_top > 0) {
        std::partial_sort(cur.begin(), cur.begin() + n_top, cur.end(),
            [](const llama_token_data & a, const llama_token_data & b) {
                return a.logit > b.logit;
            });
    }

    // apply softmax
    float max_l = -std::numeric_limits<float>::infinity();
    if (n_top > 0) {
        max_l = cur[0].logit; // partial_sort guarantees the absolute maximum is at index 0
    } else {
        for (const auto & t : cur) {
            max_l = std::max(max_l, t.logit);
        }
    }
    float cum_sum = 0.0f;
    for (auto & t : cur) {
        float p = expf(t.logit - max_l);
        t.p = p;
        cum_sum += p;
    }
    for (auto & t : cur) {
        t.p /= cum_sum;
    }

    return cur;
}

std::string safe_json_to_str(const json & data) {
    return data.dump_safe();
}

// TODO: reuse llama_detokenize
template <class Iter>
static std::string tokens_to_str(const llama_vocab * ctx, Iter begin, Iter end) {
    std::string ret;
    for (; begin != end; ++begin) {
        ret += common_token_to_piece(ctx, *begin);
    }

    return ret;
}

std::string tokens_to_str(llama_context * ctx, const llama_tokens & tokens) {
    auto model = llama_get_model(ctx);
    return tokens_to_str(llama_model_get_vocab(model), tokens.begin(), tokens.end());
}

std::string tokens_to_str(const llama_vocab * vocab, const llama_tokens & tokens) {
    return tokens_to_str(vocab, tokens.begin(), tokens.end());
}

// format incomplete utf-8 multibyte character for output
std::string tokens_to_output_formatted_string(const llama_context * ctx, const llama_token token) {
    std::string out = token == LLAMA_TOKEN_NULL ? "" : common_token_to_piece(ctx, token);

    // if the size is 1 and first bit is 1, meaning it's a partial character
    //   (size > 1 meaning it's already a known token)
    if (out.size() == 1 && (out[0] & 0x80) == 0x80) {
        std::stringstream ss;
        ss << std::hex << (out[0] & 0xff);
        std::string res(ss.str());
        out = "byte: \\x" + res;
    }

    return out;
}

// format server-sent event (SSE), return the formatted string to send
// note: if data is a json array, it will be sent as multiple events, one per item
std::string format_oai_sse(const json & data) {
    std::ostringstream ss;
    auto send_single = [&ss](const json & data) {
        ss << "data: " <<
            safe_json_to_str(data) <<
            "\n\n"; // required by RFC 8895 - A message is terminated by a blank line (two line terminators in a row).
    };

    if (data.is_array()) {
        for (const auto & item : data) {
            send_single(item);
        }
    } else {
        send_single(data);
    }

    return ss.str();
}

std::string format_oai_resp_sse(const json & data) {
    std::ostringstream ss;
    auto send_single = [&ss](const json & event_obj) {
        ss << "event: " << event_obj.at("event").get<std::string>() << "\n";
        ss << "data: " << safe_json_to_str(event_obj.at("data")) << "\n\n";
    };

    if (data.is_array()) {
        for (const auto & item : data) {
            send_single(item);
        }
    } else {
        send_single(data);
    }

    return ss.str();
}

std::string format_anthropic_sse(const json & data) {
    std::ostringstream ss;

    auto send_event = [&ss](const json & event_obj) {
        if (event_obj.contains("event") && event_obj.contains("data")) {
            ss << "event: " << event_obj.at("event").get<std::string>() << "\n";
            ss << "data: " << safe_json_to_str(event_obj.at("data")) << "\n\n";
        } else {
            ss << "data: " << safe_json_to_str(event_obj) << "\n\n";
        }
    };

    if (data.is_array()) {
        for (const auto & event : data) {
            send_event(event);
        }
    } else {
        send_event(data);
    }

    return ss.str();
}

bool is_valid_utf8(const std::string & str) {
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(str.data());
    const unsigned char* end = bytes + str.length();

    while (bytes < end) {
        if (*bytes <= 0x7F) {
            // 1-byte sequence (0xxxxxxx)
            bytes++;
        } else if ((*bytes & 0xE0) == 0xC0) {
            // 2-byte sequence (110xxxxx 10xxxxxx)
            if (end - bytes < 2 || (bytes[1] & 0xC0) != 0x80)
                return false;
            bytes += 2;
        } else if ((*bytes & 0xF0) == 0xE0) {
            // 3-byte sequence (1110xxxx 10xxxxxx 10xxxxxx)
            if (end - bytes < 3 || (bytes[1] & 0xC0) != 0x80 || (bytes[2] & 0xC0) != 0x80)
                return false;
            bytes += 3;
        } else if ((*bytes & 0xF8) == 0xF0) {
            // 4-byte sequence (11110xxx 10xxxxxx 10xxxxxx 10xxxxxx)
            if (end - bytes < 4 || (bytes[1] & 0xC0) != 0x80 ||
                (bytes[2] & 0xC0) != 0x80 || (bytes[3] & 0xC0) != 0x80)
                return false;
            bytes += 4;
        } else {
            // Invalid UTF-8 lead byte
            return false;
        }
    }

    return true;
}

llama_tokens format_prompt_infill(
        const llama_vocab * vocab,
        const json & input_prefix,
        const json & input_suffix,
        const json & input_extra,
        const int n_batch,
        const int n_predict,
        const int n_ctx,
        const bool spm_infill,
        const llama_tokens & tokens_prompt
    ) {
    // TODO: optimize this block by reducing memory allocations and movement

    // use FIM repo-level pattern:
    // ref: https://arxiv.org/pdf/2409.12186
    //
    // [FIM_REP]myproject
    // [FIM_SEP]filename0
    // extra chunk 0
    // [FIM_SEP]filename1
    // extra chunk 1
    // ...
    // [FIM_SEP]filename
    // [FIM_PRE]prefix[FIM_SUF]suffix[FIM_MID]prompt
    //
    llama_tokens extra_tokens;
    extra_tokens.reserve(n_ctx);

    auto tokens_prefix = tokenize_mixed(vocab, input_prefix, false, false);
    auto tokens_suffix = tokenize_mixed(vocab, input_suffix, false, false);

    if (llama_vocab_fim_rep(vocab) != LLAMA_TOKEN_NULL) {
        // TODO: make project name an input
        static const auto k_fim_repo = common_tokenize(vocab, "myproject\n", false, false);

        extra_tokens.push_back(llama_vocab_fim_rep(vocab));
        extra_tokens.insert(extra_tokens.end(), k_fim_repo.begin(), k_fim_repo.end());
    }
    for (const auto & chunk : input_extra) {
        // { "text": string, "filename": string }
        const std::string text     = json_value(chunk, "text",     std::string());
        const std::string filename = json_value(chunk, "filename", std::string("tmp"));

        if (llama_vocab_fim_sep(vocab) != LLAMA_TOKEN_NULL) {
            const auto k_fim_file = common_tokenize(vocab, filename + "\n", false, false);

            extra_tokens.insert(extra_tokens.end(), llama_vocab_fim_sep(vocab));
            extra_tokens.insert(extra_tokens.end(), k_fim_file.begin(), k_fim_file.end());
        } else {
            // chunk separator in binary form to avoid confusing the AI
            static const char k_chunk_prefix_str[] = {0x0a, 0x0a, 0x2d, 0x2d, 0x2d, 0x20, 0x73, 0x6e, 0x69, 0x70, 0x70, 0x65, 0x74, 0x20, 0x2d, 0x2d, 0x2d, 0x0a, 0x0a, 0x00};
            static const auto k_chunk_prefix_tokens = common_tokenize(vocab, k_chunk_prefix_str, false, false);

            extra_tokens.insert(extra_tokens.end(), k_chunk_prefix_tokens.begin(), k_chunk_prefix_tokens.end());
        }

        const auto chunk_tokens = common_tokenize(vocab, text, false, false);
        extra_tokens.insert(extra_tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
    }

    if (llama_vocab_fim_sep(vocab) != LLAMA_TOKEN_NULL) {
        // TODO: current filename
        static const auto k_fim_file = common_tokenize(vocab, "filename\n", false, false);

        extra_tokens.insert(extra_tokens.end(), llama_vocab_fim_sep(vocab));
        extra_tokens.insert(extra_tokens.end(), k_fim_file.begin(), k_fim_file.end());
    }

    // for now pick FIM context to fit in a batch (ratio prefix:suffix = 3:1, TODO: configurable?)
    const int n_prefix_take = std::min<int>(tokens_prefix.size(),                3*(n_batch/4));
    const int n_suffix_take = std::min<int>(tokens_suffix.size(), std::max<int>(0, (n_batch/4) - (2 + tokens_prompt.size())));

    SRV_DBG("n_prefix_take = %d, n_suffix_take = %d, total = %d\n", n_prefix_take, n_suffix_take, (n_prefix_take + n_suffix_take));

    // fill the rest of the context with extra chunks
    const int n_extra_take = std::min<int>(std::max<int>(0, n_ctx - (n_batch) - 2*n_predict), extra_tokens.size());

    tokens_prefix.erase(tokens_prefix.begin(), tokens_prefix.begin() + tokens_prefix.size() - n_prefix_take);
    tokens_suffix.resize(n_suffix_take);

    tokens_prefix.insert(tokens_prefix.begin(), llama_vocab_fim_pre(vocab));
    tokens_prefix.insert(tokens_prefix.end(),   tokens_prompt.begin(), tokens_prompt.end());
    tokens_suffix.insert(tokens_suffix.begin(), llama_vocab_fim_suf(vocab));

    auto embd_inp = spm_infill ? tokens_suffix : tokens_prefix;
    auto embd_end = spm_infill ? tokens_prefix : tokens_suffix;

    if (llama_vocab_get_add_bos(vocab)) {
        embd_inp.insert(embd_inp.begin(), llama_vocab_bos(vocab));
    }

    SRV_DBG("extra: n_ctx = %d, n_extra_take = %d, n_extra = %d\n", n_ctx, n_extra_take, (int) extra_tokens.size());

    // put the extra context before the FIM prefix
    embd_inp.insert(embd_inp.begin(), extra_tokens.end() - n_extra_take, extra_tokens.end());

    embd_inp.insert(embd_inp.end(), embd_end.begin(), embd_end.end());
    embd_inp.push_back(llama_vocab_fim_mid(vocab));

    return embd_inp;
}

std::string format_rerank_template(
        const std::string & tmpl,
        const std::string & query,
        const std::string & doc) {
    std::string prompt;
    prompt.reserve(tmpl.size());
    for (size_t pos = 0; pos < tmpl.size();) {
        if (tmpl.compare(pos, 7, "{query}") == 0) {
            prompt += query;
            pos += 7;
        } else if (tmpl.compare(pos, 10, "{document}") == 0) {
            prompt += doc;
            pos += 10;
        } else {
            prompt += tmpl[pos++];
        }
    }
    return prompt;
}

server_tokens format_prompt_rerank(
        const struct llama_model * model,
        const struct llama_vocab * vocab,
        mtmd_context * mctx,
        const std::string & query,
        const std::string & doc,
        const std::vector<raw_buffer> & query_files,
        const std::vector<raw_buffer> & doc_files,
        const mtmd_helper_init_opt & init_opt) {
    server_tokens result = {};

    // media must be spliced through the mtmd pipeline
    if ((!query_files.empty() || !doc_files.empty()) && mctx == nullptr) {
        throw std::invalid_argument("multimodal rerank input requires --mmproj");
    }

    const char * rerank_prompt = llama_model_chat_template(model, "rerank");

    if (rerank_prompt != nullptr) {
        // multimodal: append one media marker per image (arrays already flattened by caller)
        std::string q = query;
        for (size_t i = 0; i < query_files.size(); i++) {
            q += get_media_marker();
        }
        std::string d = doc;
        for (size_t i = 0; i < doc_files.size(); i++) {
            d += get_media_marker();
        }

        std::string prompt = format_rerank_template(rerank_prompt, q, d);

        if (query_files.empty() && doc_files.empty()) {
            server_tokens tokens = tokenize_input_subprompt(vocab, mctx, prompt, false, true, init_opt);
            result.push_back(tokens);
        } else {
            // process_mtmd_prompt returns a complete mtmd server_tokens; return it directly
            // (push_back into a non-mtmd result would hit the NULL placeholder tokens)
            std::vector<raw_buffer> files;
            files.insert(files.end(), query_files.begin(), query_files.end());
            files.insert(files.end(), doc_files.begin(),   doc_files.end());
            return process_mtmd_prompt(mctx, prompt, files, init_opt);
        }
    } else {
        if (!query_files.empty() || !doc_files.empty()) {
            throw std::invalid_argument("multimodal rerank input requires a model with a rerank chat template");
        }

        // Get EOS token - use SEP token as fallback if EOS is not available
        server_tokens query_tokens = tokenize_input_subprompt(vocab, mctx, query, false, false, init_opt);
        server_tokens doc_tokens   = tokenize_input_subprompt(vocab, mctx, doc,   false, false, init_opt);
        llama_token eos_token = llama_vocab_eos(vocab);
        if (eos_token == LLAMA_TOKEN_NULL) {
            eos_token = llama_vocab_sep(vocab);
        }

        if (llama_vocab_get_add_bos(vocab)) {
            result.push_back(llama_vocab_bos(vocab));
        }
        result.push_back(query_tokens);
        if (llama_vocab_get_add_eos(vocab)) {
            result.push_back(eos_token);
        }
        if (llama_vocab_get_add_sep(vocab)) {
            result.push_back(llama_vocab_sep(vocab));
        }
        result.push_back(doc_tokens);
        if (llama_vocab_get_add_eos(vocab)) {
            result.push_back(eos_token);
        }
    }

    return result;
}

//
// server_subproc
//

FILE * server_reserve_stdout() {
    fflush(stdout);
    // the reserved stream is not inherited, grandchildren get stdout and stderr of their own
#ifdef _WIN32
    int fd = _dup(_fileno(stdout));
    GGML_ASSERT(fd >= 0);
    SetHandleInformation((HANDLE) _get_osfhandle(fd), HANDLE_FLAG_INHERIT, 0);
    _dup2(_fileno(stderr), _fileno(stdout));
    SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE));
    FILE * f = _fdopen(fd, "w");
#else
    int fd = fcntl(fileno(stdout), F_DUPFD_CLOEXEC, 0);
    GGML_ASSERT(fd >= 0);
    dup2(fileno(stderr), fileno(stdout));
    FILE * f = fdopen(fd, "w");
#endif
    GGML_ASSERT(f);
    return f;
}

bool server_subproc::has_output() {
    FILE * files[SERVER_SUBPROC_STREAMS] = { sproc.stdout_file(), sproc.stderr_file() };
    for (int i = 0; i < SERVER_SUBPROC_STREAMS; i++) {
        if (out_handles[i] >= 0) {
            continue;
        }
        if (!files[i]) {
            return false;
        }
#ifdef _WIN32
        HANDLE h = (HANDLE) _get_osfhandle(_fileno(files[i]));
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        out_handles[i] = (intptr_t) h;
#else
        int fd = fileno(files[i]);
        if (fd < 0) {
            return false;
        }
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
        out_handles[i] = fd;
#endif
    }
    return true;
}

bool server_subproc::output_closed() const {
    return out_closed[SERVER_SUBPROC_STDOUT] && out_closed[SERVER_SUBPROC_STDERR];
}

int server_subproc::read_output(server_subproc_stream stream, char * buf, size_t len) {
    if (out_closed[stream]) {
        return -1;
    }
    if (!has_output()) {
        out_closed[stream] = true;
        return -1;
    }
#ifdef _WIN32
    HANDLE h     = (HANDLE) out_handles[stream];
    DWORD  avail = 0;
    if (!PeekNamedPipe(h, NULL, 0, NULL, &avail, NULL)) {
        out_closed[stream] = true; // pipe broken, child gone
        return -1;
    }
    if (avail == 0) {
        return 0;
    }
    DWORD to_read = avail < (DWORD) len ? avail : (DWORD) len;
    DWORD got     = 0;
    if (!ReadFile(h, buf, to_read, &got, NULL) || got == 0) {
        out_closed[stream] = true;
        return -1;
    }
    return (int) got;
#else
    while (true) {
        ssize_t r = read((int) out_handles[stream], buf, len);
        if (r > 0) {
            return (int) r;
        }
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return 0;
        }
        out_closed[stream] = true; // EOF or error
        return -1;
    }
#endif
}

server_fd_waiter::server_fd_waiter() {
#ifndef _WIN32
    int fds[2];
    GGML_ASSERT(pipe(fds) == 0);
    for (int fd : fds) {
        fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    }
    wake_fd[0] = fds[0];
    wake_fd[1] = fds[1];
#endif
}

server_fd_waiter::~server_fd_waiter() {
#ifndef _WIN32
    close((int) wake_fd[0]);
    close((int) wake_fd[1]);
#endif
}

void server_fd_waiter::wake() {
#ifndef _WIN32
    char c = 1;
    (void) !write((int) wake_fd[1], &c, 1);
#endif
}

void server_signal_notify(server_fd_waiter & waiter, std::atomic<int> & received, int sig) {
    const int saved_errno = errno; // write() in wake() may change it
    received.store(sig);
    waiter.wake();
    errno = saved_errno;
}

void server_signal_exit(const char * msg) {
#ifdef _WIN32
    fputs(msg, stderr);
#else
    (void) !write(STDERR_FILENO, msg, strlen(msg));
#endif
    std::_Exit(1);
}

void server_fd_waiter::wait(const std::vector<server_subproc *> & procs, std::vector<bool> & ready, int64_t timeout_ms) {
    ready.assign(procs.size(), false);
#ifdef _WIN32
    // no waitable wait exists for anonymous pipes, so poll them in 50 ms steps
    bool any = false;
    for (size_t i = 0; i < procs.size(); i++) {
        server_subproc * p = procs[i];
        ready[i] = !p->has_output();
        for (int s = 0; s < SERVER_SUBPROC_STREAMS && !ready[i]; s++) {
            DWORD avail = 0;
            if (!p->out_closed[s] && (!PeekNamedPipe((HANDLE) p->out_handles[s], NULL, 0, NULL, &avail, NULL) || avail > 0)) {
                ready[i] = true; // data or broken pipe, read_output() tells which
            }
        }
        any = any || ready[i];
    }
    if (!any) {
        int64_t step = timeout_ms < 0 ? 50 : std::min<int64_t>(timeout_ms, 50);
        std::this_thread::sleep_for(std::chrono::milliseconds(step));
    }
#else
    std::vector<pollfd> pfds;
    pfds.reserve(procs.size() * SERVER_SUBPROC_STREAMS + 1);
    pfds.push_back({ (int) wake_fd[0], POLLIN, 0 });
    for (auto * p : procs) {
        const bool open = p->has_output();
        for (int s = 0; s < SERVER_SUBPROC_STREAMS; s++) {
            pfds.push_back({ open && !p->out_closed[s] ? (int) p->out_handles[s] : -1, POLLIN, 0 }); // poll() skips negative fds
        }
    }
    int timeout = timeout_ms < 0 ? -1 : (int) std::min<int64_t>(timeout_ms, std::numeric_limits<int>::max());
    int r = poll(pfds.data(), pfds.size(), timeout);
    if (r < 0 && errno != EINTR) {
        LOG_ERR("%s: poll() failed: %s\n", __func__, strerror(errno));
    }
    if (pfds[0].revents) {
        char buf[64];
        while (read((int) wake_fd[0], buf, sizeof(buf)) > 0) {}
    }
    for (size_t i = 0; i < procs.size(); i++) {
        ready[i] = !procs[i]->has_output();
        for (int s = 0; s < SERVER_SUBPROC_STREAMS; s++) {
            ready[i] = ready[i] || pfds[1 + i * SERVER_SUBPROC_STREAMS + s].revents != 0;
        }
    }
#endif
}

//
// server_role
//

server_role::server_role() {
    if (is_managed_by_router()) {
        cmd_out = server_reserve_stdout();
    }
}

server_role::~server_role() {
    if (cmd_out) {
        fclose(cmd_out);
    }
}

std::string server_get_model_name(const common_params & params) {
    if (!params.model_alias.empty()) {
        // backward compat: use first alias as model name
        return *params.model_alias.begin();
    }
    if (!params.model.get_name().empty()) {
        return params.model.get_name();
    }
    if (!params.model.url.empty()) {
        // -mu before the download: the path the model will be stored at
        return common_get_default_local_path(params.model.url);
    }
    // fallback: derive model name from file name
    return std::filesystem::path(params.model.path).filename().string();
}

bool server_role::is_managed_by_router() {
    return std::getenv(SERVER_ENV_ROUTER_PORT) != nullptr;
}

server_role_type server_role::get_role() {
    const char * role = std::getenv(SERVER_ENV_CHILD_ROLE);
    return server_role_type_from_str(role ? role : "");
}

std::thread server_role::setup(const std::function<void(int)> & shutdown_handler) {
    // setup thread for monitoring stdin
    return std::thread([shutdown_handler]() {
        // wait for EOF on stdin
        SRV_INF("%s", "child server monitoring thread started, waiting for EOF on stdin...\n");
        bool eof = false;
        while (true) {
            std::string line;
            if (!std::getline(std::cin, line)) {
                // EOF detected, that means the router server is unexpectedly exit or killed
                eof = true;
                break;
            }
            if (line.find(CMD_ROUTER_TO_CHILD_EXIT) != std::string::npos) {
                SRV_INF("%s", "exit command received, exiting...\n");
                shutdown_handler(0);
                break;
            }
        }
        if (eof) {
            SRV_INF("%s", "EOF on stdin detected, forcing shutdown...\n");
            exit(1);
        }
    });
}

void server_role::notify_to_router(const std::string & state, const json & payload) {
    json data = {
        {"state", state},
        {"payload", payload},
    };
    std::lock_guard<std::mutex> lk(mtx_stdout);
    fprintf(cmd_out, "%s%s\n", CMD_CHILD_TO_ROUTER_STATE, safe_json_to_str(data).c_str());
    fflush(cmd_out);
}

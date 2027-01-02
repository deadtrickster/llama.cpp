#include "server-slot-sched.h"
#include "server-delta.h"
#include "server-embd.h"
#include "server-http.h"
#include "cache-vfs.h"
#include "server-sched-observe.h"

#include "../../src/llama-ext.h" // staging API: the position-window sequence serializer behind --cache-tier-group-tokens

#include "common.h"
#include "file-lock.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"
#define XXH_STATIC_LINKING_ONLY // XXH64_state_t on the stack: a section read in pieces is hashed as it lands
#include "hash/xxhash/xxhash.h" // the record sections' checksums, the same hash the row groups are named by

#include <algorithm>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_set>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#if defined(_WIN32)
#include <process.h>
#define getpid _getpid
#else
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#endif
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min, int64_t below) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // [ckpt-tier] a state in the store is a resume point like a resident one (the cut reads it back); whether
            // the state is really there is the restore's question, which falls to the next lower candidate when not
            if ((int64_t) cur.n_tokens >= below) {
                return false;
            }
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->tokens.empty()) {
                // the header of a known file is not read again
                entry.tokens = std::move(it->tokens);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_header(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.tokens.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// tool calls can put the last user message several tasks back
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->id_task == id_task || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user) {
            res.push_back(ckpt);
        }
    }

    return res;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state) {
    const auto & tokens = state.prompt.tokens;

    if (tokens.empty() || state.data.main.empty()) {
        return false;
    }
    if (!are_lora_equal(state.prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const auto checkpoints = select_checkpoints(state.prompt);
    const std::string name = make_name(compat, tokens.get_hash());

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return true;
        }
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;
    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        for (const auto & ckpt : checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        out.close();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() > limit_size - size_file) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

static bool is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    return f_keep >= 0.25f && f_keep > f_keep_best && lcp > lcp_best;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        if (is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min)) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    return find(tokens, n_prefix_min, n_tokens_max, f_keep_min) != entries.end();
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min) {
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);

        res.prompt.tokens = std::move(cur.tokens);

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.main.data(), header.size_main);
        read_bytes(in, res.data.drft.data(), header.size_drft);

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            consume_bytes(remaining, sizeof(ckpt_header));
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            consume_bytes(remaining, ckpt_header.size_tgt);
            consume_bytes(remaining, ckpt_header.size_dft);
            consume_bytes(remaining, ckpt_header.size_spec);

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->tokens.size(), it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += (size_t) state.n_tokens_indexed();
    }

    return res;
}

//
// [l2-spill] level-2 (disk) tier: evicted entries spill to disk instead of
// being destroyed. Only the bulk buffers go out; tokens and checkpoint metadata
// stay in RAM, so prefix matching in load() never touches the disk.
//

static const uint32_t L2_SPILL_MAGIC = 0x4C325350; // "L2SP"

// version 2 puts a self-describing header in front of the bulk, so a reader can tell what prompt a
// file holds without touching the KV state behind it:
//   u32 magic, u32 version, u64 header_bytes (size of everything below, seek target)
//     u64 n_bytes + bytes           -- server_tokens::serialize()
//     u32 n_ckpt, per checkpoint: i64 n_tokens, i32 id_task, i32 pos_min, i32 pos_max, u64 state_bytes
//   <bulk> data.main, data.drft, then the carried checkpoint states concatenated in header order
// files of another version are ignored, not deleted
static const uint32_t L2_SPILL_VERSION = 4; // v3 adds the deep_reuse flag to the header; v4 adds each checkpoint's carried state size

// v5 names row groups instead of carrying the KV: the header gains `u32 n_groups`, then per group
//   i64 pos_lo, i32 n_window, u64 hash_hi, u64 hash_lo
// and the payload holds only the state a span cannot carry. v6 adds the rows between the last whole window and
// the tip; v7 lays the payload out as checksummed sections with a manifest at the END of the file - last on
// purpose, so a writer that stopped half-way leaves no manifest rather than one that lies. Each is a separate
// version and not a flag on the last, because a reader that cannot fetch groups must not pretend it restored a
// conversation. Whole-state records stay v4.
static const uint32_t L2_SPILL_VERSION_GROUPS = 5;
static const uint32_t L2_SPILL_VERSION_TAIL   = 6;
static const uint32_t L2_SPILL_VERSION_SECTIONS = 7;
// v8: a checkpoint's state may live in the checkpoint store rather than behind the header. The per-checkpoint
// entry of the header gains a byte saying which, and the id of the state when it is named. A record of every
// earlier version reads as before, and the payload is laid out as at v7
static const uint32_t L2_SPILL_VERSION_NAMED = 8;
// v9: the draft context's rows are row groups like the target's, named in a second list after the target's, and
// the drft section holds only what a span cannot carry. The rows past the draft's last whole window ride in a
// drft_tail section. A record without a draft context is laid out exactly as a v8 one
static const uint32_t L2_SPILL_VERSION_DRAFT = 9;
// v10: the state sections hold a hybrid's r and s rows as bf16 (--cache-tier-state-dtype bf16), so each of those rows
// is half the bytes its type tag is named for in f32. The header and the manifest are laid out as at v9, and a
// v10 record reads without the flag: the narrowed sections carry the dtype they were written in
static const uint32_t L2_SPILL_VERSION_STATE16 = 10;
// v11: the same sections hold the rows as f8_e4m3 with one absmax float scale in front of each row (--cache-state-
// dtype f8), a quarter of their f32 bytes. As at v10 the header and manifest are laid out as at v9, and the reader
// takes the dtype from each section's own tag
static const uint32_t L2_SPILL_VERSION_STATEF8 = 11;
// v12: a window may be named by several ids in a row, each at most --cache-group-tokens rows, when its positions hold
// more rows than that (an image's tokens share a position). Laid out as v11. Written only for a list with such a
// window, so a build that takes id i for window i never reads one
static const uint32_t L2_SPILL_VERSION_ROWS = 12;

// the most rows one group holds: a window's own length, so no group is larger than a text window. 0 writes every
// window whole (test hook LLAMA_SERVER_L2_ROWS_CAP, the layout before v12)
static uint32_t l2_rows_cap(int32_t group_tokens) {
    static const int pin = []() {
        const char * e = std::getenv("LLAMA_SERVER_L2_ROWS_CAP");
        return e != nullptr ? std::atoi(e) : -1;
    }();

    if (pin >= 0) {
        return (uint32_t) pin;
    }

    return group_tokens > 0 ? (uint32_t) group_tokens : 0;
}

// the row runs of the windows from window w0 on, rows[i] rows in window w0 + i: one run per window, or
// ceil(rows / cap) runs of at most cap rows for a window holding more
static void l2_window_runs(int32_t gt, int w0, const std::vector<uint32_t> & rows, uint32_t cap,
        std::vector<llama_state_span_rows> & runs) {
    runs.clear();

    for (int w = 0; w < (int) rows.size(); ++w) {
        const llama_pos p0 = (llama_pos) (w0 + w) * gt;
        const llama_pos p1 = p0 + gt;

        if (cap == 0 || rows[w] <= cap) {
            runs.push_back({ p0, p1, 0, UINT32_MAX });
            continue;
        }

        for (uint32_t r = 0; r < rows[w]; r += cap) {
            runs.push_back({ p0, p1, r, r + cap >= rows[w] ? UINT32_MAX : r + cap });
        }
    }
}

// which section a manifest entry names, in the order the writer lays them down
enum l2_section_id : uint32_t {
    L2_SECTION_MAIN = 1, // the state a span does not carry: a hybrid's recurrent half, a dense model's framing
    L2_SECTION_DRFT = 2, // the draft model's state a span does not carry
    L2_SECTION_CKPT = 3, // the carried checkpoint states, concatenated in header order
    L2_SECTION_TAIL = 4, // the rows past the last whole window, which only a conversation's tip record has
    L2_SECTION_DRFT_TAIL = 5, // v9: the draft's rows past its last whole window, which only a tip record has
};

// one section as the manifest describes it. The offset is from the start of the file, so a reader goes straight
// to what it wants instead of walking past everything before it
struct l2_section_ref {
    uint32_t id     = 0;
    uint64_t offset = 0;
    uint64_t len    = 0;
    uint64_t crc    = 0;
};

static const uint32_t L2_DELTA_MAGIC    = 0x31544C44; // "DLT1", the delta record at the end of a header
static const uint32_t L2_DELTA_PARENT   = 0x32544C44; // "DLT2", after it: the record of the response it continued
static const uint32_t L2_LORA_MAGIC     = 0x3141524C; // "LRA1", the adapter config of a non-base record, after the deltas
static const uint32_t L2_MANIFEST_MAGIC = 0x4C324D46; // "L2MF", the manifest at the end of a v7 record
static const uint32_t L2_TRAILER_MAGIC  = 0x4C325452; // "L2TR", the fixed 12 bytes a v7 record ends with

// the envelope this build writes a record in: v10 when the payload holds a narrowed state, v8 when the checkpoint
// store is open, v7 otherwise. 6 and 7 are test hooks: they write a record the previous layout's way, so the read
// path for an older record can be tested at all. A checked-in fixture cannot do it - the model key carries the
// model file's size and mtime - and a version below 6 would drop the tip's rows, a change in kind
static uint32_t l2_record_version(bool named, common_cache_state_dtype dtype) {
    static const uint32_t pin = []() {
        const char * e = std::getenv("LLAMA_SERVER_L2_RECORD_VERSION");
        return e != nullptr ? (uint32_t) std::atoi(e) : 0;
    }();

    if (pin == L2_SPILL_VERSION_TAIL || pin == L2_SPILL_VERSION_SECTIONS) {
        return pin;
    }

    // a narrowed state is a layout an older build must not read: its reader meets a section tagged with a dtype it
    // cannot widen and refuses the whole restore. The version says so, and the rule for a version this build does
    // not know is to leave the file
    if (dtype == COMMON_CACHE_STATE_DTYPE_F8) {
        return L2_SPILL_VERSION_STATEF8;
    }
    if (dtype == COMMON_CACHE_STATE_DTYPE_BF16) {
        return L2_SPILL_VERSION_STATE16;
    }

    return named ? L2_SPILL_VERSION_DRAFT : L2_SPILL_VERSION_SECTIONS;
}

// [ckpt-tier] whether a record this build writes can name a state the store holds (v8 and up). A pinned older layout
// (LLAMA_SERVER_L2_RECORD_VERSION) carries the states inline, so a tiered state would leave the record with no bytes
bool l2_ckpt_named_records() {
    return l2_record_version(true, COMMON_CACHE_STATE_DTYPE_F32) >= L2_SPILL_VERSION_NAMED;
}

llama_state_seq_flags server_state_flags(common_cache_state_dtype dtype, llama_state_seq_flags base) {
    switch (dtype) {
        case COMMON_CACHE_STATE_DTYPE_F8:   return base | LLAMA_STATE_SEQ_FLAGS_STATE_F8;
        case COMMON_CACHE_STATE_DTYPE_BF16: return base | LLAMA_STATE_SEQ_FLAGS_STATE_BF16;
        default:                            return base;
    }
}

llama_state_seq_flags server_prompt_cache::state_flags(llama_state_seq_flags base) const {
    return server_state_flags(state_dtype, base);
}

// append-only writer for the fixed-size header section, built in memory so its length is known first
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

// cursor over a header section that has already been read into RAM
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

// the bytes of one group on its way to the packs: its own vector, or a range of a staging slab or a checkpoint's
// state shared with it (common_state_buf copies share the payload). Read-only once staged
struct l2_bytes {
    common_state_buf  buf;
    std::vector<char> own;
    size_t            off = 0;
    size_t            n   = 0;

    l2_bytes() = default;
    l2_bytes(std::vector<char> && v) : own(std::move(v)), n(own.size()) {}
    l2_bytes(const common_state_buf & b, size_t off, size_t n) : buf(b), off(off), n(n) {}

    const char * data() const {
        const common_state_buf & b = buf;   // the const overload: the non-const one detaches a shared payload
        return b.capacity() > 0 ? reinterpret_cast<const char *>(b.data()) + off : own.data();
    }
    size_t size() const { return n; }
};

// [stream] one section's bytes as a producer hands them over: `produce` calls `put` for every piece, in order, and
// says whether exactly `n` came out
using l2_stream_put = std::function<bool(const void * p, size_t n)>;
struct l2_stream_src {
    size_t                                        n = 0;
    std::function<bool(const l2_stream_put & put)> produce;
};
struct l2_stream_sources {
    l2_stream_src main, drft, tail, drft_tail;
};

// one write to disk: the header bytes built on the server thread, and the entry's buffers
struct server_prompt_cache::l2_write_job {
    uint64_t    uid = 0;
    // the job names a cache entry and holds it (`loading`) from submit until poll_writes() applies its result: an
    // erase() met with the write in flight marks the entry dropped instead of freeing it, and the entry can no
    // longer leave the list between the write starting and its result landing. A chunk job names no entry
    bool        holds_entry = false;
    std::string path;
    std::string header;           // magic, version, identifying header
    common_state_buf main;
    common_state_buf drft;
    // the states of the checkpoints this file carries, concatenated in header order. the
    // checkpoints themselves are not moved out of the entry: this is a copy of what they already hold, so a
    // write-through snapshot and an evicted entry both keep working in RAM while the file lands
    std::vector<char> ckpt;
    size_t      n_ckpt_states = 0; // how many of those states the ckpt section carries, the rest being metadata only
    // what the header says about those checkpoints, copied off the prompt before the entry can lose it: their depth
    // and position metadata in header order, and the bytes of each state the record carries (0 = metadata only). The
    // entry keeps this once the write lands, so a restore can read the states back out of the record
    std::vector<common_prompt_checkpoint> ckpt_meta;
    std::vector<uint64_t>                 ckpt_sizes;
    // v8: the selected checkpoints' states by id, in checkpoint order (a zero hash = inline or absent), and the
    // payloads of the ones the checkpoint store does not hold yet. Hashed and copied on the server thread, where
    // the bytes are in hand; appended to the store by the writer, with everything else that touches a disk
    std::vector<cache_group_id>                               ckpt_named;
    std::vector<std::pair<cache_group_id, l2_bytes>>          new_ckpt_states;
    size_t      bytes_ckpt = 0;          // staged against the permit, given back with the job
    size_t      n_ckpt_new = 0;
    size_t      bytes_ckpt_written = 0;
    size_t      bytes = 0;
    bool        release_ram = false;
    bool        through     = false; // a write-through copy: the entry never held these bytes
    int         n_tokens = 0;
    // [l2-wear] what made this write happen, and what its framing costs (header, manifest, trailer): the two
    // figures the counters need that are not already a byte range of the job
    int         trigger    = L2_WEAR_EVICT;
    size_t      bytes_meta = 0;
    // [ram-first] the conversation's class, for the per-class byte counters
    bool        batch      = false;
    // a chunked snapshot: the rows go to the packs and nothing else. no file, no header, no index entry, so the
    // result is routed back to the sequence that walked them rather than to an entry
    bool        groups_only = false;
    // [ckpt-tier] one checkpoint state's write and nothing else: the tier pass gives an older checkpoint's arena
    // slab back once its bytes are in the store. `tier_ckpt` is the checkpoint whose state this is
    bool        ckpt_only = false;
    std::shared_ptr<const common_prompt_checkpoint> tier_ckpt;
    cache_group_id tier_id;
    size_t      tier_n = 0;
    int         seq         = -1;
    // the record's version, which decides how the payload behind the header is laid out: v4 back to back, v7 as
    // sections with a manifest. The header carries it too; the writer needs it before the header is on disk
    uint32_t    version  = L2_SPILL_VERSION;
    int64_t     t_start = 0;
    int         status = 0;       // 0 in flight, 1 written, -1 failed
    std::string err;

    // a v5 record: the groups it names, and the payloads of the ones the store does not hold yet.
    // The bytes were read out of the sequence and hashed on the server thread, where they were in hand; the
    // writes to the packs happen here, with everything else that touches a disk
    std::vector<cache_group_id>                               groups;
    std::vector<std::pair<cache_group_id, l2_bytes>>          new_groups;

    // a v6 record's tail: the rows between the last whole window and the tip, which no group names.
    // They follow the checkpoint states in the file, and only a record written for a conversation's tip has them
    common_state_buf tail;
    bool             has_tail = false;

    // v9: the draft context's rows as groups, window for window with `groups`, and the draft's own tail rows
    // past its last whole window. The payloads go through `new_groups` with the target's
    std::vector<cache_group_id> draft_groups;
    common_state_buf            drft_tail;
    size_t      bytes_drft_tail = 0;     // staged against the permit, given back with the job
    size_t      n_draft_new = 0;
    size_t      bytes_draft_written = 0;

    // the rows staged for the packs, and what the writer found it did not already hold. staged is charged to
    // the write-through permit and given back with the job; written is what reached the disk, which is what
    // the log line quotes - a shared prefix dedups to nothing, and that is the number worth seeing
    size_t bytes_groups         = 0;
    size_t n_groups_new         = 0;
    size_t bytes_groups_written = 0;

    // the ids this job wrote rather than found: they are the ones a failed job leaves behind, and the only ones a
    // punch may take for it. A group it deduped belongs to whoever wrote it, and is another record's to name
    std::vector<cache_group_id> wrote;
    std::vector<cache_group_id> wrote_ckpt;
    // [shard] this job first tried its owner and came back to write here: its groups and states may be the
    // owner's, read back from the peers' stores before the record lands locally
    bool local_fallback = false;

    // [wear] an entry from RAM written as row groups: the writer splits these blobs by window, and the header is
    // built there once the list is known. split_dft is null when the draft rides whole in `drft`
    // [shard] the owner's directory (http://HOST:PORT/dN) this job's bytes go to instead of this box's disk
    std::string forward;
    // [shard] a takeover's record: once it lands, this old owner's record is released
    release_req release;
    // [shard] a takeover's or a fallback's tip record: the seat's release adopts it
    bool tip_adoptable = false;

    // [stream] a pass the arena could not stage: where its bytes lie in the sequence, read on the writer thread. The
    // epochs say whether the sequence changed under the read; the header is built once the rows are named
    struct plan_free {
        void operator()(llama_state_plan * p) const { llama_state_plan_free(p); }
    };
    struct stream_run {
        llama_state_span_rows run{};
        int32_t               sec_tgt = -1;
        int32_t               sec_dft = -1;
        size_t                sz_tgt  = 0;
        size_t                sz_dft  = 0;
    };
    std::unique_ptr<llama_state_plan, plan_free> plan;
    std::vector<stream_run>   s_runs;
    int32_t                   s_sec_main = -1, s_sec_drft = -1, s_sec_tail = -1, s_sec_drft_tail = -1;
    llama_context *           s_ctx_tgt = nullptr;
    llama_context *           s_ctx_dft = nullptr;
    llama_seq_id              s_seq     = -1;
    uint64_t                  s_epoch_tgt = 0, s_epoch_dft = 0;
    cache_pack_store *        s_fwd_rows = nullptr;   // [shard] the owner's store as this box sees it, taken on the loop
    int32_t                   s_window = 0;
    bool                      s_draft_rows = false;
    int                       s_n_snap = 0;
    int                       s_ckpt_depth = 0;
    server_tokens             s_tokens;
    server_prompt_cache_state s_hdr;
    std::vector<char>         s_packed;
    bool s_valid() const {
        return llama_state_seq_epoch(s_ctx_tgt, s_seq) == s_epoch_tgt &&
               (s_ctx_dft == nullptr || llama_state_seq_epoch(s_ctx_dft, s_seq) == s_epoch_dft);
    }

    struct buf_give {
        void operator()(uint8_t * b) const { cache_direct_buf_give(b); }
    };
    std::unique_ptr<uint8_t, buf_give> s_buf;   // the bounce every read of the plan goes through
    l2_stream_sources                  s_srcs;
    struct stream_send {
        cache_group_id id;
        int32_t        sec = -1;
        size_t         n   = 0;
    };
    std::vector<stream_send>           s_sends;   // [shard] the rows the owner lacks

    // the sections the record body reads from the plan while it is written. A staged job's sizes are its buffers'
    const l2_stream_sources * src = nullptr;
    bool   streamed      = false;
    size_t s_main        = 0;
    size_t s_drft        = 0;
    size_t s_tail        = 0;
    size_t s_drft_tail   = 0;
    size_t n_main()      const { return streamed ? s_main : main.size(); }
    size_t n_drft()      const { return streamed ? s_drft : drft.size(); }
    size_t n_tail()      const { return streamed ? s_tail : tail.size(); }
    size_t n_drft_tail() const { return streamed ? s_drft_tail : drft_tail.size(); }

    std::shared_ptr<llama_state_blob> split_tgt;
    std::shared_ptr<llama_state_blob> split_dft;
    common_state_buf                  split_src_main;
    common_state_buf                  split_src_drft;
    server_prompt_cache_state         split_hdr;
    std::vector<char>                 split_packed;
    int                               split_window = 0;
    bool                              split_media  = false;
};

template <typename Out>
static void l2_write_record_body(Out & f, server_prompt_cache::l2_write_job & job_ref);

// [mover] one record being read for a restore, on the mover thread. It carries everything the read needs,
// copied off the entry: the loop owns the entry and the ladder may erase it while the read is in flight. The
// bytes land here, and the loop installs from them - so the disk is never touched on the server thread
struct server_prompt_cache::l2_fetch_job {
    l2_record_meta meta;            // which record, and everything needed to read it
    uint64_t       key = 0;         // the identity the loop matches against (meta, hashed once)
    std::atomic<bool> done{false};
    bool           ok  = false;
    std::string    err;
    double         t_read_ms = 0.0;

    // where the bytes land. One buffer per section, as the live path has them in the entry, so
    // install_groups() and the whole-state reader take the same shapes either way
    common_state_buf main, drft, tail, drft_tail;
    std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
    size_t      bytes = 0;          // what the staging holds, counted against stage_bytes_cap
    int64_t     t_done_ms = 0;      // when it finished, for the TTL that drops an unclaimed read
    bool        corrupt = false;    // the record is malformed (a checksum, a torn section): only then may it go
    bool        arena_full = false; // the state arena had no room for it: the launch waits instead of prefilling
    bool        peer_down  = false; // [peer-wait] the record's peer did not answer: the launch waits for it
    std::shared_ptr<server_task_watch> watch;   // [queue-pos] the stream waiting on this read
};

// [arena] set by the last unspill_meta on this thread: it failed for room in the state arena, not for the record
static thread_local bool l2_arena_refused_tl = false;
// [peer-wait] the record's peer did not answer: a miss that passes when it is back, not a dead record
static thread_local bool l2_peer_down_tl = false;

// the part of an entry that identifies it: prompt tokens plus the position metadata of each
// checkpoint (data_* empty). Cheap to read; the KV bulk that follows it in the file is not
struct l2_spill_index_entry {
    server_tokens tokens;
    std::vector<common_prompt_checkpoint> checkpoints;
    // per checkpoint (same order): how many bytes of its state the payload carries, 0 for
    // metadata only. a checkpoint with no state is not restorable - load_tgt() answers true for an empty
    // buffer - so this is what tells a reader which of the metadata entries it may turn into a real one
    std::vector<uint64_t> ckpt_state_bytes;
    bool deep_reuse = false; // persisted so granularity survives a restart

    // [lora-id] the adapter config the record was made under, base when the header names none
    server_lora_id lora;

    // v5: the row groups the record's rows live in, in window order. Empty for a v2-v4 record,
    // whose bulk follows the header in the file itself
    std::vector<cache_group_id> groups;

    // v6: a grouped record for a conversation's tip carries the rows past the last whole window
    // after the checkpoint states. The window is in the group list, the length is in the tokens, so a reader
    // knows which positions the tail holds without being told - but only once it knows the block is there
    bool has_tail = false;

    // v9: the record carries the draft's rows past its last whole window in a section of their own
    bool draft_tail = false;

    // v7: the record's sections as its manifest names them. Empty for a record that predates the
    // manifest, and a record whose manifest cannot be read is not indexed at all
    std::vector<l2_section_ref> sections;

    // v8: per checkpoint, the store entry holding its state; a zero hash says the state is inline or absent
    std::vector<cache_group_id> ckpt_named;

    // v9: the draft context's rows per window, in the same window order as `groups`; a zero hash is a window the
    // draft held no rows in
    std::vector<cache_group_id> draft_groups;

    // [delta] the response record the header carries, if any
    std::shared_ptr<server_delta_link> delta;
};

// [index-view] the tokens of one block of a view's prefix index. A view holds these and not the record's token list:
// at 140k tokens the list is 0.68 MiB with its group ids, and the index of a thousand such records is RAM no budget
// of this tier ever saw. The hash covers the token ids, and a media chunk's id where one starts - get_common_prefix()
// compares media by id, and two different images are both LLAMA_TOKEN_NULL
//
// The block is the smallest granularity at or above 8 tokens that keeps the index at 512 hashes (4 KiB) whatever the
// record's length: a 40-token record hashes every 8 tokens, a 140k one every 274. A view's match is exact for a
// record the request covers whole and rounded down to a block otherwise, which is a lower bound
static size_t l2_view_block_for(size_t n) {
    const size_t b = (n + 511) / 512;
    return b < 8 ? 8 : b;
}

static uint64_t l2_view_block_hash(const server_tokens & t, size_t from, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;

    const auto feed = [&h](const void * p, size_t len) {
        const uint8_t * b = (const uint8_t *) p;
        for (size_t i = 0; i < len; ++i) {
            h ^= b[i];
            h *= 0x100000001b3ull;
        }
    };

    const uint64_t len = n;
    feed(&len, sizeof(len));

    // operator[] and not get_tokens(): a server with a projector marks every prompt has_mtmd, and get_tokens()
    // refuses one of those even when the prompt carries no chunk
    const size_t end = std::min(from + n, t.size());

    for (size_t i = from; i < end; ++i) {
        const llama_token & tok = t[i];
        feed(&tok, sizeof(tok));

        if (t.has_mtmd && tok == LLAMA_TOKEN_NULL) {
            // a chunk's interior tokens are LLAMA_TOKEN_NULL as well: only its first one names it, and the hash
            // reads the chunk there (find_chunk() throws on an interior token)
            const server_media_ref * chunk = t.find_chunk_at(i);
            if (chunk == nullptr) {
                continue;
            }
            const char *   id    = mtmd_input_chunk_get_id(chunk->get());
            const uint64_t n_tok = mtmd_input_chunk_get_n_tokens(chunk->get());
            feed(&n_tok, sizeof(n_tok));
            if (id != nullptr) {
                feed(id, strlen(id));
            }
        }
    }

    return h;
}

// [peer-index] the blocks of a whole prompt: one hash per block of tokens, and the tail's over what is left
static size_t l2_view_hash(const server_tokens & t, std::array<uint64_t, 512> & blocks, uint64_t & tail, size_t & block) {
    const size_t n  = t.size();
    block = l2_view_block_for(n);
    const size_t nb = n / block;

    for (size_t b = 0; b < nb; ++b) {
        blocks[b] = l2_view_block_hash(t, b * block, block);
    }

    tail = n % block != 0 ? l2_view_block_hash(t, nb * block, n % block) : 0;
    return nb;
}

// [index-view] the hashes of the given list: what a prefix match needs and the length, and the entry's own token
// list is emptied
static void l2_state_view_of(server_prompt_cache_state & st, const server_tokens & tokens) {
    if (tokens.empty()) {
        return;
    }
    st.view_tokens   = (int) tokens.size();
    st.view_media    = tokens.has_media();
    st.view_has_mtmd = tokens.has_mtmd;
    if (!st.view_blocks) {
        st.view_blocks = std::make_shared<std::array<uint64_t, 512>>();
    }
    st.view_n_blocks = l2_view_hash(tokens, *st.view_blocks, st.view_tail, st.view_block);
    st.prompt.tokens = server_tokens();
}

// [index-view] turn a disk-only entry into a view: the hashes a prefix match needs and the length, and the token list
// goes. A view materialized for a restore has both, and this drops the list again while keeping the hashes it was
// verified against
static void l2_state_view(server_prompt_cache_state & st) {
    if (st.view_indexed()) {
        st.prompt.tokens = server_tokens();
        return;
    }
    if (st.prompt.tokens.empty()) {
        return;
    }
    l2_state_view_of(st, st.prompt.tokens);
}

// [delta-lazy] a link whose records keep what a lookup compares and no seam or window, the way the index holds a
// record read from a file. A live record is written to the record's shape first, against the record's tokens
static bool l2_read_header(std::istream & f, const std::string & path, bool has_mtmd, l2_spill_index_entry * out,
        uint32_t * version_out, bool * corrupt, bool lazy_delta);

static std::shared_ptr<server_delta_link> l2_lazy_link(const std::shared_ptr<server_delta_link> & link,
        const server_tokens * tokens) {
    if (!link) {
        return nullptr;
    }
    const auto lazy = [&](const server_delta_record_ptr & r) -> server_delta_record_ptr {
        if (!r || r->window_lazy) {
            return r;
        }
        if (r->tokens) {
            if (tokens == nullptr || tokens->empty()) {
                return r;
            }
            const std::string blob = server_delta_serialize(*r, *tokens);
            if (!blob.empty()) {
                if (auto l = server_delta_deserialize_lazy(blob.data(), blob.size())) {
                    return l;
                }
            }
            return r;
        }
        auto c = std::make_shared<server_delta_record>(*r);
        c->window      = json::array();
        c->seam        = std::string();
        c->window_lazy = true;
        return c;
    };
    const auto r = link->get();
    if (!r) {
        return link;   // a live link whose record is not final yet: it belongs to the state, not to the index
    }
    const auto p  = link->parent();
    const auto lr = lazy(r);
    const auto lp = lazy(p);
    if (lr == r && lp == p) {
        return link;
    }
    auto out = std::make_shared<server_delta_link>();
    if (lr) {
        out->set_record(lr);
        out->set_final();
    }
    if (lp) {
        out->set_parent(lp);
    }
    return out;
}

// [index-view] a disk-only entry a restore or a lookup materialized goes back to what the index holds: the token
// list goes, and a record's seam and window with it. A mirrored entry is on disk too, so the record holds them
static void l2_settle_view(server_prompt_cache_state & st, bool has_mtmd) {
    if (st.prompt.delta && !st.prompt.delta->get()) {
        return;   // the response still runs: the link's record is the state's, not the index's
    }
    if (st.prompt.delta) {
        st.prompt.delta = l2_lazy_link(st.prompt.delta, &st.prompt.tokens);
        const auto r = st.prompt.delta ? st.prompt.delta->get() : nullptr;
        const auto p = st.prompt.delta ? st.prompt.delta->parent() : nullptr;
        if ((r && (r->tokens || !r->window_lazy)) || (p && (p->tokens || !p->window_lazy))) {
            // the live shape could not be written as a record: the header carries what the record kept
            if (st.spilled()) {
                const auto     fp = cache_vfs_istream(st.spill_path);
                std::istream & f  = *fp;
                l2_spill_index_entry idx;
                uint32_t             version = 0;
                if (f && l2_read_header(f, st.spill_path, has_mtmd, &idx, &version, nullptr, true) && idx.delta) {
                    if (auto nr = idx.delta->get()) {
                        auto out = std::make_shared<server_delta_link>();
                        out->set_record(nr);
                        out->set_final();
                        if (auto np = idx.delta->parent()) {
                            out->set_parent(np);
                        }
                        st.prompt.delta = out;
                    }
                }
            }
            const auto r2 = st.prompt.delta ? st.prompt.delta->get() : nullptr;
            const auto p2 = st.prompt.delta ? st.prompt.delta->parent() : nullptr;
            if ((r2 && (r2->tokens || !r2->window_lazy)) || (p2 && (p2->tokens || !p2->window_lazy))) {
                st.prompt.delta = nullptr;   // not in the record either: no lookup can use it
            }
        }
    }
    l2_state_view(st);
}
// FNV-1a over a byte range, used for both the model fingerprint and the per-prompt part of a file name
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

// spill files outlive the process that wrote them, so the name has to be reproducible by a successor
// and has to say which model the KV inside belongs to: another model's KV passes every size check the
// loader makes and then decodes as silent garbage, so the model key is a correctness device.
//   l2p-<model_key>-<n_tokens>-<hash of the serialized tokens>.spill
// the "l2p-" prefix separates these from the "l2-<pid>-<seq>.spill" scratch files of earlier versions
static const char * L2_SPILL_PREFIX = "l2p-";

// [shard] the directory of another box's record: the conversation's owner. "" for a local path
static std::string l2_owner_of(const std::string & path) {
    if (!cache_vfs_remote(path)) {
        return "";
    }
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

// [shard] a file of a directory: the filesystem's join for a local one, which is what the listings always named
// files by, and a plain slash for another box's
static std::string l2_join(const std::string & dir, const std::string & name) {
    return cache_vfs_remote(dir) ? dir + "/" + name : (std::filesystem::path(dir) / name).string();
}

static std::string l2_spill_name(const std::string & model_key, int n_tokens, const std::vector<char> & packed) {
    return std::string(L2_SPILL_PREFIX) + model_key
         + "-" + std::to_string(n_tokens)
         + "-" + l2_hex64(l2_hash(packed.data(), packed.size()))
         + ".spill";
}

// [serve-pending] the record this box is in the middle of is the marker a reading peer sees: l2_write_durable
// writes the header - the record's name, its tokens, its groups - into <name>.tmp, then the row data, then renames
// it onto <name>. A serve that finds the .tmp and not the record knows a record is coming and waits for it rather
// than answering a miss, and there is nothing extra to keep in step: a write that fails removes its own .tmp

static void l2_write_header(std::ostream & f, uint32_t version, const server_prompt_cache_state & state,
        const std::vector<char> & packed, const std::vector<uint64_t> & ckpt_bytes,
        const std::vector<cache_group_id> * groups = nullptr, const std::vector<cache_group_id> * ckpt_named = nullptr,
        const std::vector<cache_group_id> * draft_groups = nullptr) {
    l2_header_writer w;

    w.put_bytes(packed.data(), packed.size());

    const uint32_t n_ckpt = (uint32_t) state.prompt.checkpoints.size();
    w.put(n_ckpt);

    uint32_t i = 0;
    for (const auto & c : state.prompt.checkpoints) {
        w.put((int64_t)   c->n_tokens);
        w.put((int32_t)   c->id_task);
        w.put((llama_pos) c->pos_min);
        w.put((llama_pos) c->pos_max);

        // v4: how much of this checkpoint's state follows the payload, so a reader that only
        // wants the metadata still knows which checkpoints it could restore from
        w.put((uint64_t) (i < ckpt_bytes.size() ? ckpt_bytes[i] : 0));

        // v8: where that state is. Named, the store entry is the checkpoint's depth and the state's hash, and
        // the size above still says how many bytes to expect from it
        if (version >= L2_SPILL_VERSION_NAMED) {
            const cache_group_id id = (ckpt_named != nullptr && i < ckpt_named->size()) ? (*ckpt_named)[i] : cache_group_id();
            const bool          named = id.hash_hi != 0 || id.hash_lo != 0;

            w.put((uint8_t) (named ? 1 : 0));

            if (named) {
                w.put(id.key.pos_lo);
                w.put(id.hash_hi);
                w.put(id.hash_lo);
            }
        }
        i++;
    }

    // one flag byte after the checkpoint metadata
    w.put((uint8_t) (state.prompt.deep_reuse ? 1 : 0));

    // v5: the groups the rows live in. The record's own identity stays the tokens - the groups are
    // how it gets to them, not what it is - so a reader that knows the tokens can find this record whether or
    // not it can fetch the groups (and one that cannot says so rather than restoring half a conversation)
    if (groups != nullptr) {
        const uint32_t n_groups = (uint32_t) groups->size();
        w.put(n_groups);

        for (const auto & g : *groups) {
            // each field is written as the type it is read back as. llama_pos is 32 bits: writing pos_lo as
            // int64_t puts 8 bytes where the reader takes 4 and desyncs every field after it, so the record
            // reads back with no groups in it
            w.put(g.key.pos_lo);
            w.put(g.key.n_window);
            w.put(g.hash_hi);
            w.put(g.hash_lo);
        }
    }

    // v9: the draft context's rows, window for window with the list above. The count is always there, so an
    // empty list is a record without a draft context and not a truncated one
    if (version >= L2_SPILL_VERSION_DRAFT) {
        w.put((uint32_t) (draft_groups != nullptr ? draft_groups->size() : 0));

        if (draft_groups != nullptr) {
            for (const auto & g : *draft_groups) {
                w.put(g.key.pos_lo);
                w.put(g.key.n_window);
                w.put(g.hash_hi);
                w.put(g.hash_lo);
            }
        }
    }

    // [delta] the record of the response that left the conversation here, after every field a reader parses: a reader
    // that does not know it stops before it and seeks past the header. Media is named by the chunk ids the record's
    // own tokens carry; a record whose media sits past this record's tokens is not written here
    if (state.prompt.delta) {
        // a record read back from disk names its tokens by count and hash: it is resolved against this state's own
        // tokens first, or a seat restored from it writes records that carry no id at all
        const server_delta_record_ptr rec = server_delta_resolve(state.prompt.delta->get(), state.prompt.tokens);
        const std::string blob = rec ? server_delta_serialize(*rec, state.prompt.tokens) : std::string();
        if (!blob.empty()) {
            w.put(L2_DELTA_MAGIC);
            w.put_bytes(blob.data(), blob.size());
            // a branch that continues the same id, or a resend of it, finds it here once this record supersedes its own
            const server_delta_record_ptr par = server_delta_resolve(state.prompt.delta->parent(), state.prompt.tokens);
            const std::string pblob = par ? server_delta_serialize(*par, state.prompt.tokens) : std::string();
            if (!pblob.empty()) {
                w.put(L2_DELTA_PARENT);
                w.put_bytes(pblob.data(), pblob.size());
            }
        }
    }

    // [lora-id] a base record writes nothing here, so a record without it is base: the records of every build before
    // this field were base or keyed apart. A reader that predates it stops at the delta, and never sees such a record
    // anyway: the model key names the config
    if (!state.prompt.lora.base()) {
        w.put(L2_LORA_MAGIC);
        w.put_bytes(state.prompt.lora.key.data(), state.prompt.lora.key.size());
    }

    const uint64_t header_bytes = w.buf.size();
    f.write(reinterpret_cast<const char *>(&header_bytes), sizeof(header_bytes));
    f.write(w.buf.data(), w.buf.size());
}

// the whole record prefix: magic, the version this record is written as, then its identifying header
static std::string l2_make_header(uint32_t version, const server_prompt_cache_state & state, const std::vector<char> & packed,
        const std::vector<uint64_t> & ckpt_bytes, const std::vector<cache_group_id> * groups = nullptr,
        const std::vector<cache_group_id> * ckpt_named = nullptr, const std::vector<cache_group_id> * draft_groups = nullptr) {
    std::ostringstream hdr(std::ios::binary);

    hdr.write(reinterpret_cast<const char *>(&L2_SPILL_MAGIC), sizeof(L2_SPILL_MAGIC));
    hdr.write(reinterpret_cast<const char *>(&version),         sizeof(version));
    l2_write_header(hdr, version, state, packed, ckpt_bytes, groups, ckpt_named, draft_groups);

    return hdr.str();
}

// the checkpoint metadata a record's header carries, in header order and without the states themselves: what an
// entry needs to say which depths it can resume from once it no longer holds their bytes
static std::vector<common_prompt_checkpoint> l2_ckpt_meta_of(const server_prompt & prompt) {
    std::vector<common_prompt_checkpoint> meta;

    meta.reserve(prompt.checkpoints.size());

    for (const auto & c : prompt.checkpoints) {
        common_prompt_checkpoint m;   // metadata only: the state bytes stay where they are

        m.n_tokens = c->n_tokens;
        m.id_task  = c->id_task;
        m.pos_min  = c->pos_min;
        m.pos_max  = c->pos_max;

        meta.push_back(m);
    }

    return meta;
}

// the checkpoints whose state this record carries, as the entry keeps them: metadata, byte count and (v8) the id in
// the checkpoint store. A depth the record does not carry is dropped rather than kept empty - load_tgt() answers
// true for an empty buffer, and the reuse loop would then skip tokens nobody computed. index_disk() filters the
// same way, so an entry of this process and one indexed from the same file describe the same resume points
static void l2_set_spilled_ckpts(server_prompt_cache_state & state, const std::vector<common_prompt_checkpoint> & meta,
        const std::vector<uint64_t> & sizes, const std::vector<cache_group_id> & named) {
    state.spilled_checkpoints.clear();
    state.spilled_ckpt_bytes.clear();
    state.spilled_ckpt_named.clear();

    for (size_t i = 0; i < meta.size() && i < sizes.size(); ++i) {
        if (sizes[i] == 0) {
            continue;
        }

        state.spilled_checkpoints.push_back(meta[i]);
        state.spilled_ckpt_bytes.push_back(sizes[i]);
        state.spilled_ckpt_named.push_back(i < named.size() ? named[i] : cache_group_id());
    }
}

// drop the RAM copy of every checkpoint state the predicate says the entry's record carries, keeping the ones it does
// not: for those the entry's own buffer is the only copy, and giving it back loses a resume point instead of a wait.
// The predicate is handed the checkpoint's position in the list, which is the order a record's header names them in
using l2_carried_fn = std::function<bool(size_t, const std::shared_ptr<const common_prompt_checkpoint> &)>;

static size_t l2_drop_carried_ckpts(server_prompt & prompt, const l2_carried_fn & carried) {
    size_t dropped = 0;
    size_t i       = 0;

    for (auto it = prompt.checkpoints.begin(); it != prompt.checkpoints.end();) {
        if (carried(i++, *it)) {
            it = prompt.checkpoints.erase(it);
            dropped++;
        } else {
            ++it;
        }
    }

    return dropped;
}

// whether the entry's RAM copy of the checkpoint at this depth is a second copy, i.e. its record carries the state
static bool l2_ckpt_is_carried(const server_prompt_cache_state & state, int64_t n_tokens) {
    for (size_t i = 0; i < state.spilled_checkpoints.size() && i < state.spilled_ckpt_bytes.size(); ++i) {
        // listed is not carried: l2_set_spilled_ckpts keeps only the depths with bytes behind them, and a record
        // that names a depth with no state is a resume point nowhere - the entry's own buffer is the only copy
        if (state.spilled_checkpoints[i].n_tokens == n_tokens) {
            return state.spilled_ckpt_bytes[i] > 0;
        }
    }

    return false;
}

// cut a prompt to the state it held at `n_tokens`: the tokens, and only the checkpoints, pins and turn starts
// that still describe that length. A file naming checkpoints past the cut restores a state nothing can resume
// (a recurrent sequence is reused from a checkpoint and nowhere else), so those are dropped, not clipped
static bool l2_prefix_at(const server_prompt & prompt, int n_tokens, server_prompt & out) {
    out.tokens = prompt.tokens.clone();
    out.lora   = prompt.lora;

    try {
        out.tokens.keep_first(n_tokens);
    } catch (const std::exception & err) {
        SRV_TRC(" - L2: cannot cut a write-through snapshot at %d tokens (%s)\n", n_tokens, err.what());
        return false;
    }

    for (const auto & c : prompt.checkpoints) {
        if (c->n_tokens <= n_tokens) {
            out.checkpoints.push_back(c);
        }
    }
    for (const auto n : prompt.pinned_n_tokens) {
        if (n <= n_tokens) {
            out.pinned_n_tokens.push_back(n);
        }
    }
    for (const auto & pin : prompt.delta_pins) {
        if (pin.n_tokens <= n_tokens) {
            out.delta_pins.push_back(pin);
        }
    }
    for (const auto n : prompt.turn_start_n_tokens) {
        if (n <= n_tokens) {
            out.turn_start_n_tokens.push_back(n);
        }
    }

    out.deep_reuse = prompt.deep_reuse;
    out.owner      = prompt.owner;
    out.delta      = prompt.delta;
    out.sessions   = prompt.sessions;

    return true;
}

// the largest header section this or any earlier build writes: the reader bounds the file's own figure by it
static constexpr uint64_t L2_HEADER_MAX_BYTES = 16ull << 20;

// read magic + version + header section from an open file, leaving the stream at the first byte
// of the bulk. `out` may be null when the caller only needs to skip the header; `version_out` is what a caller
// that skips it still needs to know, because the layout of the bulk depends on it. `corrupt` tells a caller that
// the file is damaged rather than short: those are the files worth putting aside. [delta-lazy] lazy_delta reads the
// header's delta records without parsing their history windows, which are read back from the file when used
static bool l2_read_header(std::istream & f, const std::string & path, bool has_mtmd, l2_spill_index_entry * out,
        uint32_t * version_out = nullptr, bool * corrupt = nullptr, bool lazy_delta = true) {
    uint32_t magic = 0, version = 0;
    if (!f.read(reinterpret_cast<char *>(&magic),   sizeof(magic)) ||
        !f.read(reinterpret_cast<char *>(&version), sizeof(version)) ||
        magic != L2_SPILL_MAGIC) {
        SRV_WRN(" - L2: bad header in %s\n", path.c_str());
        return false;
    }

    if (version < 2 || version > L2_SPILL_VERSION_ROWS) {
        // not ours to interpret and not ours to delete
        SRV_WRN(" - L2: %s has format version %u, expected 2..%u - ignoring the file\n",
                path.c_str(), version, L2_SPILL_VERSION_ROWS);
        return false;
    }

    if (version_out != nullptr) {
        *version_out = version;
    }

    uint64_t header_bytes = 0;
    if (!f.read(reinterpret_cast<char *>(&header_bytes), sizeof(header_bytes))) {
        SRV_WRN(" - L2: truncated header in %s\n", path.c_str());
        return false;
    }

    // the length is a field of the file, and a reader that trusts it asks the allocator for whatever a flipped
    // bit happens to say. It cannot exceed what the file has left, nor any header this build ever writes
    {
        const std::streamoff here = f.tellg();
        f.seekg(0, std::ios::end);
        const std::streamoff total = f.tellg();
        f.seekg(here);

        if (here < 0 || total < here || header_bytes > (uint64_t) (total - here) ||
            header_bytes > L2_HEADER_MAX_BYTES) {
            SRV_WRN(" - L2: %s says its header is %llu bytes of a %lld-byte file - not a record\n",
                    path.c_str(), (unsigned long long) header_bytes, (long long) total);
            if (corrupt != nullptr) {
                *corrupt = true;
            }
            return false;
        }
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
        common_prompt_checkpoint c;

        if (!r.get(c.n_tokens) || !r.get(c.id_task) || !r.get(c.pos_min) || !r.get(c.pos_max)) {
            SRV_WRN(" - L2: malformed checkpoint section in %s\n", path.c_str());
            return false;
        }

        // v2 and v3 files carry no checkpoint state at all
        uint64_t state_bytes = 0;
        if (version >= 4 && !r.get(state_bytes)) {
            SRV_WRN(" - L2: malformed checkpoint state section in %s\n", path.c_str());
            return false;
        }

        // v8: a named state is fetched from the checkpoint store by depth and hash, and the size above is what
        // to expect from it; anything but 0 and 1 is a layout this reader does not know
        cache_group_id named;
        if (version >= L2_SPILL_VERSION_NAMED) {
            uint8_t where = 0;
            if (!r.get(where)) {
                SRV_WRN(" - L2: malformed checkpoint state section in %s\n", path.c_str());
                return false;
            }
            if (where == 1) {
                named.key.n_window = 1;
                if (!r.get(named.key.pos_lo) || !r.get(named.hash_hi) || !r.get(named.hash_lo)) {
                    SRV_WRN(" - L2: malformed checkpoint state section in %s\n", path.c_str());
                    return false;
                }
            } else if (where != 0) {
                SRV_WRN(" - L2: %s names a checkpoint state location %u this reader does not know - ignoring the file\n",
                        path.c_str(), where);
                return false;
            }
        }

        out->checkpoints.push_back(std::move(c));
        out->ckpt_state_bytes.push_back(state_bytes);
        out->ckpt_named.push_back(named);
    }

    // v2 files predate the flag and read as false
    if (version >= 3) {
        uint8_t dr = 0;
        if (!r.get(dr)) {
            SRV_WRN(" - L2: malformed deep_reuse flag in %s\n", path.c_str());
            return false;
        }
        out->deep_reuse = dr != 0;
    }

    // v5: the groups the rows live in, and therefore the fact that the payload behind this header
    // is not the KV. a reader that cannot fetch groups treats the record as a miss - see grouped_record()
    if (version >= L2_SPILL_VERSION_GROUPS) {
        uint32_t n_groups = 0;
        if (!r.get(n_groups)) {
            SRV_WRN(" - L2: malformed group section in %s\n", path.c_str());
            return false;
        }

        // a count the header cannot hold is a damaged file, not a reservation to attempt
        if ((size_t) (r.end - r.p) < (size_t) n_groups * (sizeof(int32_t) + sizeof(int32_t) +
                sizeof(uint64_t) + sizeof(uint64_t))) {
            SRV_WRN(" - L2: %s names more group entries than its header holds\n", path.c_str());
            if (corrupt != nullptr) {
                *corrupt = true;
            }
            return false;
        }

        out->groups.reserve(n_groups);

        for (uint32_t i = 0; i < n_groups; ++i) {
            cache_group_id g;

            if (!r.get(g.key.pos_lo) || !r.get(g.key.n_window) || !r.get(g.hash_hi) || !r.get(g.hash_lo)) {
                SRV_WRN(" - L2: malformed group entry in %s\n", path.c_str());
                return false;
            }

            out->groups.push_back(g);
        }

        // a v6 record always carries the tail block. A v7 one carries it only when the manifest names a tail
        // section - the version says how the payload is laid out, not what is in it - so the caller that reads the
        // manifest sets this
        out->has_tail = version == L2_SPILL_VERSION_TAIL;
    }

    // v9: the draft's rows, window for window with the target's. A v9 record always carries the count, so an
    // empty list is a record without a draft context and not a truncated one
    if (version >= L2_SPILL_VERSION_DRAFT) {
        uint32_t n_draft = 0;
        if (!r.get(n_draft)) {
            SRV_WRN(" - L2: malformed draft group section in %s\n", path.c_str());
            return false;
        }

        // the same for the draft's list: a count past the header is damage, not a list to build
        if ((size_t) (r.end - r.p) < (size_t) n_draft * (sizeof(int32_t) + sizeof(int32_t) +
                sizeof(uint64_t) + sizeof(uint64_t))) {
            SRV_WRN(" - L2: %s names more draft entries than its header holds\n", path.c_str());
            if (corrupt != nullptr) {
                *corrupt = true;
            }
            return false;
        }

        out->draft_groups.reserve(n_draft);

        for (uint32_t i = 0; i < n_draft; ++i) {
            cache_group_id g;

            if (!r.get(g.key.pos_lo) || !r.get(g.key.n_window) || !r.get(g.hash_hi) || !r.get(g.hash_lo)) {
                SRV_WRN(" - L2: malformed draft group entry in %s\n", path.c_str());
                return false;
            }

            out->draft_groups.push_back(g);
        }
    }

    // [delta] [lora-id] optional tagged blobs; a delta that does not parse is no record, not a bad header
    uint32_t ext = 0;
    std::vector<char> blob;
    while (r.get(ext) && r.get_bytes(blob)) {
        if (ext == L2_DELTA_MAGIC) {
            // [delta-lazy] the index keeps the id and what a lookup compares; the windows stay in the file
            if (auto rec = lazy_delta ? server_delta_deserialize_lazy(blob.data(), blob.size())
                                      : server_delta_deserialize(blob.data(), blob.size())) {
                out->delta = std::make_shared<server_delta_link>();
                out->delta->set_record(std::move(rec));
                out->delta->set_final();
            }
        } else if (ext == L2_DELTA_PARENT) {
            if (out->delta) {
                if (auto par = lazy_delta ? server_delta_deserialize_lazy(blob.data(), blob.size())
                                          : server_delta_deserialize(blob.data(), blob.size())) {
                    out->delta->set_parent(std::move(par));
                }
            }
        } else if (ext == L2_LORA_MAGIC) {
            out->lora.key.assign(blob.begin(), blob.end());
        }
    }

    return true;
}

// whether a record's rows are in the packs rather than behind its header. one place asks, so no path that
// restores a conversation can miss the question
static bool grouped_record(const l2_spill_index_entry & entry) {
    return !entry.groups.empty();
}

// like lru_find over the resident entries, but prefers the least-recently-used INACTIVE entry (older than
// active_seconds) before touching any active one, so a busy conversation is not moved to disk while an idle
// one still holds RAM
static std::list<server_prompt_cache_state>::iterator lru_find_inactive_first(
        std::list<server_prompt_cache_state> & states, int64_t active_seconds,
        const server_prompt_cache_state * keep = nullptr) {
    const int64_t now       = ggml_time_us();
    const int64_t threshold = active_seconds * 1000000;

    auto best = states.end();

    // pass 1: the LRU resident entry that is already inactive
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == keep || it->loading || !it->resident || it->writing || !it->prompt.delta_pins.empty() ||
                (active_seconds > 0 && now - it->t_last_used <= threshold)) {
            continue;
        }
        if (best == states.end() || it->t_last_used < best->t_last_used) {
            best = it;
        }
    }
    if (best != states.end()) {
        return best;
    }

    // pass 2: the LRU resident entry, active or not. An entry a restore is installing is not a candidate: spilling
    // it clears the buffers the install is still reading groups out of ([restore-slice])
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (&*it == keep || !it->resident || it->writing || it->loading || !it->prompt.delta_pins.empty()) {
            continue;
        }
        if (best == states.end() || it->t_last_used < best->t_last_used) {
            best = it;
        }
    }
    return best;
}


// a record written to its .tmp, synced, renamed, and its directory synced: after a power loss the name holds the
// whole record or does not exist. Written O_DIRECT in aligned blocks, because a record in the page cache is charged
// to this cgroup beside the mlocked state buffers; without O_DIRECT it is written buffered and DONTNEED after
class l2_durable_writer : public std::streambuf {
public:
    static constexpr size_t BLOCK = 4096;
    static constexpr size_t CAP   = CACHE_DIRECT_BUF_CAP;

    bool open(const char * path, bool want_direct) {
#if defined(__linux__) && defined(O_DIRECT)
        if (want_direct) {
            fd_ = ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0666);
            if (fd_ >= 0) {
                direct_ = true;
            } else {
                note_mode(false, path, strerror(errno));
            }
        }
#else
        (void) want_direct;
#endif
        if (fd_ < 0) {
            fd_ = ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
        }
        if (fd_ < 0) {
            return false;
        }
        if (direct_) {
            note_mode(true, path, "");
        }
        buf_ = reinterpret_cast<char *>(cache_direct_buf_take());
        if (buf_ == nullptr) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        return true;
    }

    // the tail block, the cut back to the true length, and the data sync the rename stands on
    bool finish() {
        if (fd_ < 0 || bad_) {
            return false;
        }
        const uint64_t len = off_ + fill_;
        if (fill_ > 0) {
            const size_t n = direct_ ? (fill_ + BLOCK - 1) / BLOCK * BLOCK : fill_;
            std::memset(buf_ + fill_, 0, n - fill_);
            if (!put(n)) {
                return false;
            }
        }
        if (direct_ && ftruncate(fd_, (off_t) len) != 0) {
            return false;
        }
        if (fdatasync(fd_) != 0) {
            return false;
        }
        if (!direct_) {
            posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        }
        ::close(fd_);
        fd_ = -1;
        return true;
    }

    bool direct() const { return direct_; }

    ~l2_durable_writer() override {
        if (fd_ >= 0) {
            ::close(fd_);
        }
        cache_direct_buf_give(reinterpret_cast<uint8_t *>(buf_));
    }

protected:
    std::streamsize xsputn(const char * s, std::streamsize n) override {
        std::streamsize done = 0;
        while (done < n) {
            if (fill_ == CAP && !put(CAP)) {
                return done;
            }
            const size_t k = std::min<size_t>(CAP - fill_, (size_t) (n - done));
            std::memcpy(buf_ + fill_, s + done, k);
            fill_ += k;
            done  += (std::streamsize) k;
        }
        return done;
    }

    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        const char c = traits_type::to_char_type(ch);
        return xsputn(&c, 1) == 1 ? ch : traits_type::eof();
    }

    int sync() override { return bad_ ? -1 : 0; }

private:
    // the first `n` bytes of the buffer at the file's write offset; whole blocks unless it is the padded tail
    bool put(size_t n) {
        size_t done = 0;
        while (done < n) {
            const ssize_t w = ::pwrite(fd_, buf_ + done, n - done, (off_t) (off_ + done));
            if (w < 0 && errno == EINTR) {
                continue;
            }
            if (w < 0 && errno == EINVAL && direct_) {
                // the filesystem took the flag at open and refuses it now: the rest goes buffered
                const int fl = fcntl(fd_, F_GETFL);
                if (fl < 0 || fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) {
                    bad_ = true;
                    return false;
                }
                direct_ = false;
                note_mode(false, "", "EINVAL on write");
                continue;
            }
            if (w <= 0) {
                bad_ = true;
                return false;
            }
            done += (size_t) w;
        }
        off_ += n;
        fill_ = 0;
        return true;
    }

    static void note_mode(bool direct, const char * path, const char * why) {
        static std::atomic<int> said{-1};
        const int want = direct ? 1 : 0;
        if (said.exchange(want) != want) {
            if (direct) {
                SRV_INF(" - L2: records are written with O_DIRECT (%s)\n", path);
            } else {
                SRV_WRN(" - L2: O_DIRECT refused (%s%s%s), records are written buffered and dropped from the page "
                        "cache after their sync\n", why, *path == '\0' ? "" : ": ", path);
            }
        }
    }

    int      fd_     = -1;
    bool     direct_ = false;
    bool     bad_    = false;
    char *   buf_    = nullptr;
    size_t   fill_   = 0;
    uint64_t off_    = 0;
};

static void l2_fsync_dir(const char * path) {
#if defined(__linux__)
    char dir[PATH_MAX];
    const char * slash = strrchr(path, '/');
    const size_t n = slash == nullptr ? 0 : (slash == path ? 1 : (size_t) (slash - path));
    if (n >= sizeof(dir)) {
        return;
    }
    memcpy(dir, path, n);
    dir[n] = '\0';
    const int fd = ::open(n == 0 ? "." : dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        fsync(fd);
        ::close(fd);
    }
#else
    (void) path;
#endif
}

// `body` writes the record; true when `path` names all of it durably. On false nothing is left under either name.
// The names live on the stack and the buffer comes from the direct-write pool: a write allocates nothing
bool l2_write_durable(const std::string & path, bool direct, std::string & err,
                      const std::function<bool(std::ostream &)> & body) {
    char tmp[PATH_MAX];
    if (path.size() + 5 > sizeof(tmp)) {
        err = "path too long";
        return false;
    }
    memcpy(tmp, path.c_str(), path.size());
    memcpy(tmp + path.size(), ".tmp", 5);
    bool ok = false;
    {
        l2_durable_writer out;
        if (!out.open(tmp, direct)) {
            err = std::string("cannot open for writing: ") + strerror(errno);
            return false;
        }
        std::ostream f(&out);
        ok = body(f) && f.good() && out.finish();
        if (!ok) {
            err = "write failed";
        }
    }
    if (!ok) {
        ::unlink(tmp);
        return false;
    }
    if (::rename(tmp, path.c_str()) != 0) {
        err = std::string("the finished record could not be given its name: ") + strerror(errno);
        ::unlink(tmp);
        return false;
    }
    l2_fsync_dir(path.c_str());
    return true;
}

template <typename V>
static void l2_write_vec(std::ostream & f, const V & v) {
    const uint64_t n = v.size();
    f.write(reinterpret_cast<const char *>(&n), sizeof(n));
    if (n > 0) {
        f.write(reinterpret_cast<const char *>(v.data()), n);
    }
}

template <typename V>
static void l2_write_vec(l2_record_pieces & f, const V & v) {
    const uint64_t n = v.size();
    f.write(reinterpret_cast<const char *>(&n), sizeof(n));
    f.ref(v.data(), n);
}

// read a payload in units: each one is handed to `run`, which is where the caller yields to the task queue, so a
// multi-gigabyte restore is a series of short stays on the server thread instead of one long one. unit 0 = the
// whole payload in a single read. the length comes first either way, so a truncated file fails in one place
static bool l2_length_fits(std::istream & f, uint64_t n, const std::string & path, const char * section) {
    const std::streamoff here = f.tellg();
    f.seekg(0, std::ios::end);
    const std::streamoff total = f.tellg();
    f.seekg(here);

    if (here < 0 || total < here || n > (uint64_t) (total - here)) {
        SRV_WRN(" - L2: %s says its %s is %llu bytes and the file has %lld left - not a record\n",
                path.c_str(), section, (unsigned long long) n, (long long) (total - here));
        return false;
    }

    return true;
}

template <typename V>
static bool l2_read_vec_units(std::istream & f, V & v, size_t unit_bytes,
                              const std::function<void(const std::function<void()> &)> & run) {
    uint64_t n = 0;
    if (!f.read(reinterpret_cast<char *>(&n), sizeof(n))) {
        return false;
    }

    v.resize(n);

    for (size_t off = 0; off < n;) {
        const size_t len = unit_bytes > 0 ? std::min<size_t>(unit_bytes, n - off) : (size_t) (n - off);
        char *       dst = reinterpret_cast<char *>(v.data()) + off;

        bool ok = false;
        run([&] { ok = (bool) f.read(dst, (std::streamsize) len); });

        if (!ok) {
            return false;
        }
        off += len;
    }

    return true;
}

//
// v7: the record's payload as sections, and the manifest that closes the file.
//

// XXH64 over a byte range. xxhash does not read the pointer for a length of 0 and a declaration annotated
// nonnull says otherwise, so an empty section hashes a byte nobody looks at
static uint64_t l2_crc(const void * p, uint64_t n) {
    static const char none = 0;
    return XXH64(n > 0 ? p : (const void *) &none, n, 0);
}

static const l2_section_ref * l2_find_section(const std::vector<l2_section_ref> & sections, uint32_t id) {
    for (const auto & s : sections) {
        if (s.id == id) {
            return &s;
        }
    }
    return nullptr;
}

// lays sections down at the current position - {u64 len, bytes, u64 crc} - and keeps the offsets the manifest has
// to name. The offset is carried rather than asked for, because the caller knows where the payload starts and an
// ostream that has to seek to tell you is a writer that can get out of step with itself
// a section's payload: copied into an ostream, referenced in place by a piece list
static void l2_put_payload(std::ostream & f, const void * p, size_t n) {
    f.write(static_cast<const char *>(p), (std::streamsize) n);
}

static void l2_put_payload(l2_record_pieces & f, const void * p, size_t n) {
    f.ref(p, n);
}

template <typename Out>
struct l2_section_writer_t {
    Out &                       f;
    uint64_t                    offset;
    std::vector<l2_section_ref> refs;

    l2_section_writer_t(Out & f_, uint64_t offset_) : f(f_), offset(offset_) {}

    template <typename V>
    void put(uint32_t id, const V & v) {
        const uint64_t n   = v.size();
        const uint64_t crc = l2_crc(v.data(), n);

        f.write(reinterpret_cast<const char *>(&n), sizeof(n));
        if (n > 0) {
            l2_put_payload(f, v.data(), n);
        }
        f.write(reinterpret_cast<const char *>(&crc), sizeof(crc));

        refs.push_back({ id, offset, n, crc });
        offset += sizeof(uint64_t) + n + sizeof(uint64_t);
    }

    // [stream] the same framing over a producer's pieces: the checksum is taken as they pass. False when the
    // producer failed or its bytes were not the `n` the length promised; the file is then not finished
    bool put_src(uint32_t id, const l2_stream_src & src) {
        const uint64_t n = src.n;
        f.write(reinterpret_cast<const char *>(&n), sizeof(n));

        XXH64_state_t st;
        XXH64_reset(&st, 0);
        uint64_t got = 0;
        const bool ok = n == 0 || (src.produce && src.produce([&](const void * p, size_t k) {
            if (got + k > n) {
                return false;
            }
            XXH64_update(&st, p, k);
            l2_put_payload(f, p, k);
            got += k;
            return true;
        }));
        if (!ok || got != n) {
            return false;
        }
        const uint64_t crc = n > 0 ? XXH64_digest(&st) : l2_crc(nullptr, 0);
        f.write(reinterpret_cast<const char *>(&crc), sizeof(crc));

        refs.push_back({ id, offset, n, crc });
        offset += sizeof(uint64_t) + n + sizeof(uint64_t);
        return true;
    }
};

using l2_section_writer = l2_section_writer_t<std::ostream>;

void l2_record_pieces::write(const char * p, std::streamsize n) {
    if (n <= 0) {
        return;
    }
    if (!list.empty() && list.back().ext == nullptr && list.back().off + list.back().n == frame.size()) {
        list.back().n += (size_t) n;
    } else {
        list.push_back({ nullptr, frame.size(), (size_t) n });
    }
    frame.append(p, (size_t) n);
    bytes += (size_t) n;
}

void l2_record_pieces::ref(const void * p, size_t n) {
    if (n > 0) {
        list.push_back({ p, 0, n });
        bytes += n;
    }
}

void l2_record_pieces::gather(std::vector<std::pair<const void *, size_t>> & out) const {
    for (const auto & pc : list) {
        out.emplace_back(pc.ext != nullptr ? pc.ext : frame.data() + pc.off, pc.n);
    }
}

void l2_record_pieces::clear() {
    frame.clear();
    list.clear();
    bytes = 0;
}

// the manifest: what sections the file holds, where they are, how long the record is. Built in memory so its own
// checksum covers everything in it, and its length is what the trailer carries - which is how a reader finds it
// without knowing how many sections to expect
static std::string l2_make_manifest(uint32_t version, const std::vector<l2_section_ref> & sections,
        uint64_t record_bytes) {
    std::string out;

    const auto put = [&out](uint32_t v) { out.append(reinterpret_cast<const char *>(&v), sizeof(v)); };
    const auto put64 = [&out](uint64_t v) { out.append(reinterpret_cast<const char *>(&v), sizeof(v)); };

    put(L2_MANIFEST_MAGIC);
    put(version);
    put((uint32_t) sections.size());

    for (const auto & s : sections) {
        put(s.id);
        put64(s.offset);
        put64(s.len);
        put64(s.crc);
    }

    put64(record_bytes);
    put64(l2_crc(out.data(), out.size()));

    return out;
}

// the manifest a v7 record ends with, found from the end of the file. false means the record is not a finished
// record: no trailer, a manifest that does not hash, a file shorter than the manifest says it is. That is the
// whole reason the manifest is written last - it is the only thing in the file that can say the file is complete
static bool l2_read_manifest(std::istream & f, const std::string & path, uint32_t version_want,
        std::vector<l2_section_ref> & sections, uint64_t & record_bytes) {
    const uint64_t trailer_bytes = sizeof(uint64_t) + sizeof(uint32_t);

    f.seekg(0, std::ios::end);
    const uint64_t size = (uint64_t) f.tellg();
    if (size < trailer_bytes) {
        return false;
    }

    f.seekg((std::streamoff) (size - trailer_bytes));

    uint64_t manifest_len = 0;
    uint32_t trailer      = 0;
    // 4 bytes of magic, 4 of version, 4 of count, 8 of length, 8 of checksum: a manifest smaller than that is
    // not a manifest, and one that runs off the start of the file is a torn write rather than a puzzle
    if (!f.read(reinterpret_cast<char *>(&manifest_len), sizeof(manifest_len)) ||
        !f.read(reinterpret_cast<char *>(&trailer), sizeof(trailer)) ||
        trailer != L2_TRAILER_MAGIC ||
        manifest_len < 3 * sizeof(uint32_t) + 2 * sizeof(uint64_t) ||
        manifest_len > size - trailer_bytes) {
        SRV_WRN(" - L2: no manifest trailer in %s\n", path.c_str());
        return false;
    }

    std::vector<char> buf(manifest_len);
    f.seekg((std::streamoff) (size - trailer_bytes - manifest_len));
    if (!f.read(buf.data(), (std::streamsize) manifest_len)) {
        SRV_WRN(" - L2: truncated manifest in %s\n", path.c_str());
        return false;
    }

    l2_header_reader r(buf);

    uint32_t magic = 0, version = 0, n_sections = 0;
    uint64_t crc = 0;

    if (!r.get(magic) || magic != L2_MANIFEST_MAGIC || !r.get(version) || version != version_want ||
        !r.get(n_sections) || n_sections > 8) {
        SRV_WRN(" - L2: malformed manifest in %s\n", path.c_str());
        return false;
    }

    std::vector<l2_section_ref> parsed;
    parsed.reserve(n_sections);

    for (uint32_t i = 0; i < n_sections; ++i) {
        l2_section_ref s;
        if (!r.get(s.id) || !r.get(s.offset) || !r.get(s.len) || !r.get(s.crc)) {
            SRV_WRN(" - L2: malformed manifest entry in %s\n", path.c_str());
            return false;
        }
        parsed.push_back(s);
    }

    uint64_t bytes = 0;
    if (!r.get(bytes) || !r.get(crc)) {
        SRV_WRN(" - L2: truncated manifest in %s\n", path.c_str());
        return false;
    }

    // everything up to the checksum the writer put there - taken from the cursor rather than recomputed, so the
    // two ends of the format cannot drift apart one field at a time
    if (crc != l2_crc(buf.data(), (uint64_t) (r.p - buf.data()) - sizeof(uint64_t))) {
        SRV_WRN(" - L2: manifest of %s does not match its checksum\n", path.c_str());
        return false;
    }

    // the manifest's word on the record's length is the one that decides whether the file is finished, so it is
    // checked against the file before anything inside it is trusted
    if (bytes > size) {
        SRV_WRN(" - L2: %s is %llu bytes, the manifest says %llu - the write did not finish\n",
                path.c_str(), (unsigned long long) size, (unsigned long long) bytes);
        return false;
    }

    for (const auto & s : parsed) {
        if (s.offset + s.len > bytes) {
            SRV_WRN(" - L2: manifest of %s names section %u past the end of the record\n",
                    path.c_str(), s.id);
            return false;
        }
    }

    sections      = std::move(parsed);
    record_bytes  = bytes;

    return true;
}

// a v7 record with no manifest is a write that stopped before the one thing that could say it finished. Keep the
// leading groups the store holds and cut the entry there; the tail and the checkpoint states go, since they sit
// behind bytes nothing has verified. A recurrent model is refused - a prefix of its rows is another conversation
static bool l2_salvage_grouped(const std::string & path, l2_spill_index_entry & entry,
        const cache_pack_store & packs, bool state_recurrent) {
    if (state_recurrent || entry.groups.empty()) {
        return false;
    }

    // the leading ids the store holds; a window with no rows in it covers its positions with nothing to hold
    size_t n_scan = 0;
    for (; n_scan < entry.groups.size(); ++n_scan) {
        const auto & g = entry.groups[n_scan];
        if ((g.hash_hi != 0 || g.hash_lo != 0) && !packs.exists(g)) {
            break;
        }
    }

    // whole windows only: the window the scan stopped in goes, with every id of it that is still there
    const auto & g0      = entry.groups[std::min(n_scan, entry.groups.size() - 1)];
    const int    n_whole = n_scan == entry.groups.size() ? l2_list_windows(entry.groups)
                                                         : (g0.key.n_window > 0 ? g0.key.pos_lo / g0.key.n_window : 0);
    const size_t n_keep  = l2_list_ids_for(entry.groups, n_whole);

    const size_t n_tokens = entry.tokens.size();

    // windows are positions: past a media chunk they hold more tokens than positions
    const llama_pos pos_keep = (llama_pos) n_whole * entry.groups[0].key.n_window;

    if (n_keep == 0 || pos_keep > entry.tokens.n_pos_of(n_tokens)) {
        return false;
    }

    const size_t depth = entry.tokens.n_tokens_below_pos(pos_keep);

    try {
        entry.tokens.keep_first(depth);
    } catch (const std::exception & e) {
        SRV_WRN(" - L2: cannot salvage %s to %zu tokens: %s\n", path.c_str(), depth, e.what());
        return false;
    }

    entry.groups.resize(n_keep);
    if (entry.draft_groups.size() > n_keep) {
        entry.draft_groups.resize(n_keep);
    }
    entry.checkpoints.clear();
    entry.ckpt_state_bytes.clear();
    entry.ckpt_named.clear();
    entry.has_tail  = false;
    entry.sections.clear();

    SRV_INF(" - L2: salvaged %s: its manifest did not land, so the record is read as the %zu tokens its %zu "
            "whole row group%s hold, of %zu - no tail, no checkpoint states\n",
            path.c_str(), depth, n_keep, n_keep == 1 ? "" : "s", n_tokens);

    return true;
}

// [salvage] a record whose write was killed: the .tmp holds its header - which names the record, its tokens and the
// row groups it meant to name - and some of those groups are in the packs. Every group is content-hashed, so the
// salvage keeps the longest prefix of consecutive groups that verify and writes that back as a complete record of
// its own, under the name the shortened token list gives it; the torn .tmp goes. A hybrid model's recurrent state
// exists only at a checkpoint, so for one the cut is the deepest checkpoint whose named state verified too: a
// prefix of its rows alone is another conversation
static bool l2_salvage_tmp(const std::string & tmp_path, const std::string & dir, const std::string & model_key,
        bool has_mtmd, bool state_recurrent, cache_pack_store * packs, cache_pack_store * packs_ckpt) {
    std::ifstream f(tmp_path, std::ios::binary);

    uint32_t              version = 0;
    l2_spill_index_entry  idx;

    if (!f || !l2_read_header(f, tmp_path, has_mtmd, &idx, &version, nullptr, /*lazy_delta*/ false) || idx.tokens.size() == 0) {
        return false;
    }

    if (version < L2_SPILL_VERSION_GROUPS || idx.groups.empty() || packs == nullptr) {
        return false;
    }

    // the leading groups, each read back and checked against the id the header names: a torn page or a punched
    // group fails its hash and ends the prefix there
    std::vector<uint8_t> buf;
    std::string          err;
    size_t               n_scan = 0;
    for (; n_scan < idx.groups.size(); ++n_scan) {
        const auto & g = idx.groups[n_scan];

        if (g.hash_hi == 0 && g.hash_lo == 0) {
            continue;   // a window with no rows in it
        }
        if (!packs->read(g, buf, /*verify*/ true, err)) {
            break;
        }
    }

    const auto & g0      = idx.groups[std::min(n_scan, idx.groups.size() - 1)];
    const int    window  = g0.key.n_window;
    const int    n_whole = n_scan == idx.groups.size() ? l2_list_windows(idx.groups) : (window > 0 ? g0.key.pos_lo / window : 0);
    const size_t n_keep  = l2_list_ids_for(idx.groups, n_whole);

    if (n_keep == 0 || window <= 0) {
        return false;
    }

    const llama_pos pos_keep = (llama_pos) n_whole * window;

    if (pos_keep > idx.tokens.n_pos_of((int) idx.tokens.size())) {
        return false;
    }

    const size_t n_tokens = idx.tokens.size();
    size_t       depth    = idx.tokens.n_tokens_below_pos(pos_keep);

    // the state a hybrid model's salvage ends in, read out of its checkpoint store below
    std::vector<uint8_t> tip_state;

    // the checkpoints this record can end at: named (in the checkpoint store) and short of the cut. A hybrid model
    // has to end at one - its recurrent state does not exist between them
    std::vector<size_t> ckpt_ok;

    for (size_t i = 0; i < idx.checkpoints.size() && i < idx.ckpt_named.size(); ++i) {
        const auto & id = idx.ckpt_named[i];

        if ((int64_t) idx.checkpoints[i].n_tokens > (int64_t) depth || (id.hash_hi == 0 && id.hash_lo == 0) || packs_ckpt == nullptr) {
            continue;
        }
        if (packs_ckpt->read(id, buf, /*verify*/ true, err)) {
            ckpt_ok.push_back(i);
        }
    }

    if (state_recurrent) {
        if (ckpt_ok.empty()) {
            SRV_INF(" - L2: %s: its write was killed and no checkpoint state it names survived - not salvaged\n",
                    tmp_path.c_str());
            return false;
        }

        // the deepest checkpoint the rows reach, and only the windows under it
        const size_t i = ckpt_ok.back();
        depth          = (size_t) idx.checkpoints[i].n_tokens;

        const int n_under = (int) depth / window;
        const size_t keep_under = l2_list_ids_for(idx.groups, n_under);

        idx.groups.resize(std::min(n_keep, keep_under));
        if (idx.draft_groups.size() > idx.groups.size()) {
            idx.draft_groups.resize(idx.groups.size());
        }
        ckpt_ok.erase(ckpt_ok.begin(), ckpt_ok.end() - 1);

        // the state at the depth the record now ends at is the checkpoint's: a hybrid model has no state between
        // checkpoints, so the record carries this one as the state it ends in, not as a resume point inside a
        // longer one
        if (!packs_ckpt->read(idx.ckpt_named[i], tip_state, /*verify*/ true, err) || tip_state.empty()) {
            return false;
        }
        ckpt_ok.clear();
    } else {
        idx.groups.resize(n_keep);
        if (idx.draft_groups.size() > n_keep) {
            idx.draft_groups.resize(n_keep);
        }
    }

    if (idx.groups.empty() || depth == 0 || depth > n_tokens) {
        return false;
    }

    try {
        idx.tokens.keep_first((int) depth);
    } catch (const std::exception & e) {
        SRV_WRN(" - L2: cannot salvage %s to %zu tokens: %s\n", tmp_path.c_str(), depth, e.what());
        return false;
    }

    // the record this one is cut down to, written whole: the header for the shorter token list and the groups that
    // verified, a manifest over no payload sections (the rows are in the packs, the states are named), and the
    // trailer. l2_write_durable puts it in place with the rename a whole record has
    const std::vector<char> packed = idx.tokens.serialize();
    const std::string       path   = (std::filesystem::path(dir) / l2_spill_name(model_key, (int) depth, packed)).string();

    std::error_code ec;

    if (std::filesystem::exists(path, ec)) {
        // a later write of the same conversation landed already: it is the better record, and the .tmp has said
        // what it had to say
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    server_prompt_cache_state st;
    std::vector<uint64_t>        ckpt_sizes;
    std::vector<cache_group_id>  ckpt_ids;

    st.prompt.deep_reuse = idx.deep_reuse;
    st.prompt.delta      = idx.delta;
    st.prompt.lora       = idx.lora;

    for (const size_t i : ckpt_ok) {
        auto c = std::make_shared<common_prompt_checkpoint>();

        c->n_tokens = idx.checkpoints[i].n_tokens;
        c->id_task  = idx.checkpoints[i].id_task;
        c->pos_min  = idx.checkpoints[i].pos_min;
        c->pos_max  = idx.checkpoints[i].pos_max;

        st.prompt.checkpoints.push_back(c);
        ckpt_sizes.push_back(i < idx.ckpt_state_bytes.size() ? idx.ckpt_state_bytes[i] : 0);
        ckpt_ids.push_back(idx.ckpt_named[i]);
    }

    const std::string header = l2_make_header(version, st, packed, ckpt_sizes, &idx.groups,
                                               ckpt_ids.empty() ? nullptr : &ckpt_ids,
                                               idx.draft_groups.empty() ? nullptr : &idx.draft_groups);

    std::string werr;

    const bool ok = l2_write_durable(path, /*direct*/ false, werr, [&](std::ostream & out) {
        out.write(header.data(), (std::streamsize) header.size());

        // the record's payload: the state it ends in, when a hybrid model's checkpoint supplied one, and the empty
        // draft section a restore always expects. The rows are in the packs and the states it names are in the
        // checkpoint store, so nothing else travels in the file
        l2_section_writer sec(out, (uint64_t) header.size());
        const std::vector<uint8_t> none;

        sec.put(L2_SECTION_MAIN, tip_state.empty() ? none : tip_state);
        sec.put(L2_SECTION_DRFT, none);

        // a sectioned record names a checkpoint section whether or not it carries one, and this one names none: the
        // checkpoint state it ends at travelled as the state in MAIN
        sec.put(L2_SECTION_CKPT, none);

        const std::string manifest = l2_make_manifest(version, sec.refs, sec.offset);
        const uint64_t    mlen     = manifest.size();

        out.write(manifest.data(), (std::streamsize) manifest.size());
        out.write(reinterpret_cast<const char *>(&mlen), sizeof(mlen));
        out.write(reinterpret_cast<const char *>(&L2_TRAILER_MAGIC), sizeof(L2_TRAILER_MAGIC));

        return out.good();
    });

    if (!ok) {
        SRV_WRN(" - L2: %s: could not write the salvaged record (%s)\n", tmp_path.c_str(), werr.c_str());
        return false;
    }

    std::filesystem::remove(tmp_path, ec);

    SRV_INF(" - L2: salvaged %s into %s: %zu tokens of %zu, %zu row group%s whose bytes verified%s\n",
            tmp_path.c_str(), path.c_str(), depth, n_tokens, idx.groups.size(), idx.groups.size() == 1 ? "" : "s",
            state_recurrent ? ", cut back to the deepest checkpoint state that verified" : "");

    return true;
}

// the aligned scratch a direct read of a record's payload comes through: a section is then a handful of reads, and
// the bounce is not a second copy of the conversation
static constexpr size_t L2_SPILL_BOUNCE_BYTES = 8ull << 20;

// a record read with a direct descriptor alongside the buffered stream: the framing - the length prefixes, the
// checksums, the manifest - is a few hundred bytes and stays on the stream, while the payload blocks, which are
// the whole cost, come in direct and never enter the page cache. `fd < 0` says the filesystem would not give a
// direct one, and the caller reads the stream the way it always did
struct l2_direct_read {
    int               fd       = -1;
    uint8_t *         bounce   = nullptr;
    size_t            bounce_n = 0;
    uint64_t          size     = 0;
    // the aligned scratch the blocks land in, for a payload that is not on the block grid: borrowed from the
    // direct-write pool, so a restore allocates no bounce of its own
    uint8_t *         borrowed = nullptr;

    l2_direct_read() = default;

    bool take_bounce() {
        static_assert(L2_SPILL_BOUNCE_BYTES == CACHE_DIRECT_BUF_CAP, "the bounce is one direct-write buffer");
        borrowed = cache_direct_buf_take();
        return borrowed != nullptr;
    }

    ~l2_direct_read() {
        if (fd >= 0) {
            cache_close_read(fd);
        }
        cache_direct_buf_give(borrowed);
    }

    l2_direct_read(const l2_direct_read &) = delete;
    l2_direct_read & operator=(const l2_direct_read &) = delete;

    bool active() const { return fd >= 0 && bounce != nullptr; }
};

// one section at the current position, read in units so that a section of several GiB yields to the task queue the
// way a whole-payload read does, and hashed as it arrives. `sec` is the manifest's word on the section and may be
// null, in which case the file's own length/checksum pair is all there is to go on
template <typename V>
static bool l2_read_section_units(std::istream & f, const std::string & path, const char * name,
        const l2_section_ref * sec, V & v, size_t unit_bytes,
        const std::function<void(const std::function<void()> &)> & run, bool with_crc,
        const l2_direct_read * direct = nullptr) {
    uint64_t n = 0;
    if (!f.read(reinterpret_cast<char *>(&n), sizeof(n))) {
        SRV_WRN(" - L2: truncated %s section in %s\n", name, path.c_str());
        return false;
    }

    if (sec != nullptr && n != sec->len) {
        SRV_WRN(" - L2: %s section of %s is %llu bytes, the manifest says %llu\n", name, path.c_str(),
                (unsigned long long) n, (unsigned long long) sec->len);
        return false;
    }

    // a section cannot be longer than what is left of the file
    if (!l2_length_fits(f, n, path, name)) {
        return false;
    }

    v.resize(n);

    // where the payload itself starts: the length prefix has just come off the stream, in both the manifest case
    // (which seeked to the section) and the walked one
    const uint64_t payload_off = (uint64_t) f.tellg();

    // the bytes of the file that a direct read can return: a file that does not end on a block boundary ends in a
    // partial block, and O_DIRECT cannot read one. What lies there - at most one block, at the end of the record -
    // comes off the buffered stream instead
    const uint64_t direct_max = direct != nullptr
        ? (direct->size & ~(uint64_t) (cache_pack_store::ALIGN - 1))
        : 0;

    for (size_t off = 0; off < n;) {
        const size_t len = unit_bytes > 0 ? std::min<size_t>(unit_bytes, n - off) : (size_t) (n - off);
        char *       dst = reinterpret_cast<char *>(v.data()) + off;

        bool        ok = false;
        std::string why;

        if (direct != nullptr) {
            const uint64_t from       = payload_off + off;
            const size_t   direct_len = from >= direct_max ? 0
                : (size_t) std::min<uint64_t>(len, direct_max - from);

            if (direct_len > 0) {
                run([&] {
                    ok = cache_read_direct(direct->fd, direct->bounce, direct->bounce_n,
                            reinterpret_cast<uint8_t *>(v.data()) + off, from, direct_len, direct->size, why);
                });

                if (!ok) {
                    SRV_WRN(" - L2: cannot read the %s section of %s (%zu of %llu bytes): %s\n", name, path.c_str(),
                            off, (unsigned long long) n, why.c_str());
                    return false;
                }
            }

            if (direct_len < len) {
                f.seekg((std::streamoff) (from + direct_len));

                run([&] { ok = (bool) f.read(dst + direct_len, (std::streamsize) (len - direct_len)); });

                if (!ok) {
                    SRV_WRN(" - L2: truncated %s section in %s (%zu of %llu bytes)\n", name, path.c_str(),
                            off + direct_len, (unsigned long long) n);
                    return false;
                }
            }
        } else {
            run([&] { ok = (bool) f.read(dst, (std::streamsize) len); });

            if (!ok) {
                SRV_WRN(" - L2: truncated %s section in %s (%zu of %llu bytes)\n", name, path.c_str(), off,
                        (unsigned long long) n);
                return false;
            }
        }

        off += len;
    }

    if (direct != nullptr) {
        // the checksum that follows the payload is read off the stream, so the stream comes back into step
        f.seekg((std::streamoff) (payload_off + n));
    }

    uint64_t crc = 0;
    if (with_crc && !f.read(reinterpret_cast<char *>(&crc), sizeof(crc))) {
        SRV_WRN(" - L2: truncated %s section in %s: no checksum\n", name, path.c_str());
        return false;
    }

    // two checks, because they catch different things: the bytes against the checksum that travelled with them
    // says the write landed, and the bytes against the manifest's copy says this is the section meant to be
    // here. A record that fails either one holds somebody else's KV. Hashed whole: the handle is opaque here
    if (with_crc && crc != l2_crc(v.data(), n)) {
        SRV_WRN(" - L2: %s section of %s does not match its checksum (%llu bytes)\n", name, path.c_str(),
                (unsigned long long) n);
        return false;
    }

    if (sec != nullptr && crc != sec->crc) {
        SRV_WRN(" - L2: %s section of %s is not the one its manifest names\n", name, path.c_str());
        return false;
    }

    return true;
}

// [l2-arena] one piece of a section read in pieces: where its bytes land, or nullptr for bytes that are read only to be
// hashed (a state this restore does not keep)
struct l2_piece {
    uint8_t * dst;
    size_t    n;
};

// the same read as l2_read_section_units(), but the section lands in the callers' buffers piece by piece instead of
// one buffer of the whole section: the checkpoint section of a record with inline states is several states of
// ~125 MiB, and each one goes straight into its own arena buffer. Bytes past the pieces, and pieces without a
// destination, pass through a fixed per-thread scratch so the checksum still covers the whole section
static bool l2_read_section_pieces(std::istream & f, const std::string & path, const char * name,
        const l2_section_ref * sec, const std::vector<l2_piece> & pieces, size_t unit_bytes,
        const std::function<void(const std::function<void()> &)> & run, bool with_crc,
        const l2_direct_read * direct, uint64_t & n_section) {
    static constexpr size_t SCRATCH = 4u << 20;
    thread_local std::unique_ptr<uint8_t[]> scratch;

    uint64_t n = 0;
    if (!f.read(reinterpret_cast<char *>(&n), sizeof(n))) {
        SRV_WRN(" - L2: truncated %s section in %s\n", name, path.c_str());
        return false;
    }
    n_section = n;

    if (sec != nullptr && n != sec->len) {
        SRV_WRN(" - L2: %s section of %s is %llu bytes, the manifest says %llu\n", name, path.c_str(),
                (unsigned long long) n, (unsigned long long) sec->len);
        return false;
    }

    if (!l2_length_fits(f, n, path, name)) {
        return false;
    }

    uint64_t want = 0;
    for (const auto & p : pieces) {
        want += p.n;
    }
    if (want > n) {
        SRV_WRN(" - L2: truncated %s section in %s: %llu bytes, the header names %llu\n", name, path.c_str(),
                (unsigned long long) n, (unsigned long long) want);
        return false;
    }

    const uint64_t payload_off = (uint64_t) f.tellg();
    const uint64_t direct_max  = direct != nullptr ? (direct->size & ~(uint64_t) (cache_pack_store::ALIGN - 1)) : 0;

    XXH64_state_t h;
    XXH64_reset(&h, 0);

    // one stretch of the section into `dst`, at `off` bytes past the payload start
    const auto read_at = [&](uint8_t * dst, uint64_t off, size_t len) {
        bool        ok = false;
        std::string why;

        if (direct != nullptr) {
            const uint64_t from       = payload_off + off;
            const size_t   direct_len = from >= direct_max ? 0 : (size_t) std::min<uint64_t>(len, direct_max - from);

            if (direct_len > 0) {
                run([&] { ok = cache_read_direct(direct->fd, direct->bounce, direct->bounce_n, dst, from, direct_len,
                                                 direct->size, why); });
                if (!ok) {
                    SRV_WRN(" - L2: cannot read the %s section of %s (%llu of %llu bytes): %s\n", name, path.c_str(),
                            (unsigned long long) off, (unsigned long long) n, why.c_str());
                    return false;
                }
            }
            if (direct_len < len) {
                f.seekg((std::streamoff) (from + direct_len));
                run([&] { ok = (bool) f.read(reinterpret_cast<char *>(dst) + direct_len,
                                             (std::streamsize) (len - direct_len)); });
                if (!ok) {
                    SRV_WRN(" - L2: truncated %s section in %s (%llu of %llu bytes)\n", name, path.c_str(),
                            (unsigned long long) (off + direct_len), (unsigned long long) n);
                    return false;
                }
            }
        } else {
            run([&] { ok = (bool) f.read(reinterpret_cast<char *>(dst), (std::streamsize) len); });
            if (!ok) {
                SRV_WRN(" - L2: truncated %s section in %s (%llu of %llu bytes)\n", name, path.c_str(),
                        (unsigned long long) off, (unsigned long long) n);
                return false;
            }
        }

        XXH64_update(&h, dst, len);

        return true;
    };

    uint64_t off = 0;

    // a piece with a destination lands in it unit by unit; a piece without one, and the section's remainder, go
    // through the scratch so they are hashed and dropped
    const auto take = [&](uint8_t * dst, uint64_t len) {
        const size_t unit = dst != nullptr ? (unit_bytes > 0 ? unit_bytes : (size_t) len)
                                           : std::min<size_t>(SCRATCH, unit_bytes > 0 ? unit_bytes : SCRATCH);
        for (uint64_t k = 0; k < len;) {
            const size_t step = (size_t) std::min<uint64_t>(unit, len - k);
            uint8_t *    to   = dst;
            if (to != nullptr) {
                to += k;
            } else {
                if (!scratch) {
                    scratch.reset(new uint8_t[SCRATCH]);
                }
                to = scratch.get();
            }
            if (!read_at(to, off, step)) {
                return false;
            }
            off += step;
            k   += step;
        }
        return true;
    };

    for (const auto & p : pieces) {
        if (!take(p.dst, p.n)) {
            return false;
        }
    }
    if (!take(nullptr, n - off)) {
        return false;
    }

    if (direct != nullptr) {
        f.seekg((std::streamoff) (payload_off + n));
    }

    uint64_t crc = 0;
    if (with_crc && !f.read(reinterpret_cast<char *>(&crc), sizeof(crc))) {
        SRV_WRN(" - L2: truncated %s section in %s: no checksum\n", name, path.c_str());
        return false;
    }

    if (with_crc && crc != XXH64_digest(&h)) {
        SRV_WRN(" - L2: %s section of %s does not match its checksum (%llu bytes)\n", name, path.c_str(),
                (unsigned long long) n);
        return false;
    }

    if (sec != nullptr && crc != sec->crc) {
        SRV_WRN(" - L2: %s section of %s is not the one its manifest names\n", name, path.c_str());
        return false;
    }

    return true;
}

// least-recently-used entry satisfying `pred`, or end()
template <typename Pred>
static std::list<server_prompt_cache_state>::iterator lru_find(
        std::list<server_prompt_cache_state> & states, Pred pred) {
    auto best = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (it->loading || !pred(*it)) {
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

    // one file, one charge: the write-through entry of a conversation and the one a shutdown spill makes for the
    // same tokens name the same path, and charging it twice evicted a conversation for bytes on the disk once
    std::set<std::string> counted;

    for (const auto & state : states) {
        // a peer's file sits on the peer's disk: it is not this replica's budget, and evicting it would only drop
        // a view of a file we do not own
        if (state.spilled() && !state.from_peer && counted.insert(state.spill_path).second) {
            res += state.spill_bytes;
        }
    }

    // the packs count as what they hold, not as what the records that name them hold: a group two
    // conversations share is one copy on disk and is charged once. Before a punch the payload is the file's own
    // size; after one the two differ and the payload is the honest number, because the punched bytes are back
    if (packs) {
        res += packs->stats().bytes_payload;
    }
    if (packs_ckpt) {
        res += packs_ckpt->stats().bytes_payload;
    }

    return res + foreign_bytes;
}

// a cache file's key, "<tag>-<16 hex>", or "" for a name that is not one of ours
static std::string l2_file_key(const std::string & name) {
    static const char * kinds[] = { "l2p-", "pkp-", "pkc-", "preamble-", "sessions-", "lock-" };

    for (const char * k : kinds) {
        const size_t n = strlen(k);
        if (name.compare(0, n, k) != 0) {
            continue;
        }
        const size_t dash = name.find('-', n);
        if (dash == std::string::npos || dash == n || name.size() < dash + 18) {
            return "";
        }
        for (size_t i = dash + 1; i < dash + 17; ++i) {
            if (!isxdigit((unsigned char) name[i])) {
                return "";
            }
        }
        const char end = name[dash + 17];
        return end == '-' || end == '.' ? name.substr(n, dash + 17 - n) : "";
    }
    return "";
}

void server_prompt_cache::scan_foreign(bool reap) {
    t_foreign_scan = ggml_time_us();

#if !defined(_WIN32)
    std::set<std::string> accounted;
    for (const auto & st : states) {
        // by name: the directory may be spelled with or without a trailing slash
        if (st.spilled() && !st.from_peer) {
            accounted.insert(std::filesystem::path(st.spill_path).filename().string());
        }
    }

    const std::string tag = model_key.substr(0, model_key.rfind('-'));
    const auto is_ours = [&](const std::string & key) {
        return key == model_key || std::find(model_key_aliases.begin(), model_key_aliases.end(), key) != model_key_aliases.end();
    };
    const auto ends = [](const std::string & name, const char * suf) {
        const size_t n = strlen(suf);
        return name.size() > n && name.compare(name.size() - n, n, suf) == 0;
    };

    const auto own = own_dirs();

    // an alias key's packs are open in the stores and disk_size() already charges the payload they index: only the
    // bytes the index no longer names (a group rewritten under the own key) are charged here
    std::map<std::string, uint64_t> indexed;
    {
        std::map<std::string, uint64_t> raw;
        if (packs) {
            packs->payload_by_path(raw);
        }
        if (packs_ckpt) {
            packs_ckpt->payload_by_path(raw);
        }
        for (const auto & [p, n] : raw) {
            indexed[std::filesystem::path(p).lexically_normal().string()] += n;
        }
    }

    struct stale_key {
        std::vector<std::string> paths;
        size_t  bytes  = 0;
        int64_t newest = 0;
        std::vector<size_t> by_dir; // [dir-caps] the same bytes, per directory
    };
    std::map<std::string, stale_key> stale;

    size_t foreign = 0;
    std::vector<size_t> foreign_by_dir(own.size(), 0);

    for (size_t di = 0; di < own.size(); ++di) {
        const auto & dir = own[di];
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
            const std::string path = entry.path().string();
            const std::string name = entry.path().filename().string();

            struct stat sb;
            if (::stat(path.c_str(), &sb) != 0 || !S_ISREG(sb.st_mode)) {
                continue;
            }
            const size_t bytes = (size_t) sb.st_blocks * 512;
            const std::string key = l2_file_key(name);

            if (!key.empty() && is_ours(key)) {
                // an indexed record and an open store's packs are charged by their own accounting; a .tmp is a
                // write in flight that lands under its final name
                if (accounted.count(name) != 0 || ends(name, ".tmp") ||
                    (key == model_key && ends(name, ".pack") && (name.rfind("pkp-", 0) == 0 || name.rfind("pkc-", 0) == 0))) {
                    continue;
                }
                if (key != model_key && ends(name, ".pack")) {
                    const auto in = indexed.find(std::filesystem::path(path).lexically_normal().string());
                    if (in != indexed.end()) {
                        const size_t rest = bytes > in->second ? bytes - in->second : 0;
                        foreign += rest;
                        foreign_by_dir[di] += rest;
                        continue;
                    }
                }
            } else if (!key.empty() && key.compare(0, tag.size() + 1, tag + "-") == 0) {
                auto & sk = stale[key];
                sk.paths.push_back(path);
                sk.bytes += bytes;
                sk.by_dir.resize(own.size(), 0);
                sk.by_dir[di] += bytes;
                sk.newest = std::max<int64_t>(sk.newest, (int64_t) sb.st_mtime);
                continue;
            }

            foreign += bytes;
            foreign_by_dir[di] += bytes;
        }
    }

    const int64_t now = (int64_t) time(nullptr);

    for (auto & [key, sk] : stale) {
        bool gone = false;

        if (reap && stale_key_seconds > 0 && now - sk.newest > stale_key_seconds) {
            // another geometry of this model is unreadable here; it goes once nothing holds its key lock
            const std::string lock_path = l2_join(disk_dir, "lock-" + key);
            const int fd = ::open(lock_path.c_str(), O_RDWR | O_CLOEXEC);
            bool free = fd < 0 ? errno == ENOENT : ::flock(fd, LOCK_EX | LOCK_NB) == 0;

            // [dir-caps] a server of that key may still keep its lock in the read-only directory
            std::string legacy_lock;
            int         fd_legacy = -1;
            if (free && !meta_legacy_dir.empty()) {
                legacy_lock = l2_join(meta_legacy_dir, "lock-" + key);
                fd_legacy   = ::open(legacy_lock.c_str(), O_RDWR | O_CLOEXEC);
                free = fd_legacy < 0 ? errno == ENOENT : ::flock(fd_legacy, LOCK_EX | LOCK_NB) == 0;
            }

            if (free) {
                size_t n = 0;
                for (const auto & path : sk.paths) {
                    n += path != lock_path && path != legacy_lock && unlink_own(path, "a stale key of this model") ? 1 : 0;
                }
                unlink_own(lock_path, "a stale key's lock");
                if (!legacy_lock.empty()) {
                    unlink_own(legacy_lock, "a stale key's lock");
                }
                SRV_WRN(" - L2: removed %zu file(s), %.3f GiB, of %s: this model under another key, unused for %lld s\n",
                        n, sk.bytes / (1024.0 * 1024.0 * 1024.0), key.c_str(), (long long) (now - sk.newest));
                gone = true;
            }
            if (fd >= 0) {
                close(fd);
            }
            if (fd_legacy >= 0) {
                close(fd_legacy);
            }
        }

        if (!gone) {
            foreign += sk.bytes;
            for (size_t di = 0; di < sk.by_dir.size(); ++di) {
                foreign_by_dir[di] += sk.by_dir[di];
            }
        }
    }

    foreign_dir_ = std::move(foreign_by_dir);

    if (foreign_bytes != foreign && (foreign > foreign_bytes + (1ull << 30) || foreign + (1ull << 30) < foreign_bytes)) {
        SRV_INF(" - L2: %.3f GiB in the cache directories are not this key's records or packs; charged to --cache-tier-disk-mib\n",
                foreign / (1024.0 * 1024.0 * 1024.0));
    }
    foreign_bytes = foreign;
#else
    GGML_UNUSED(reap);
#endif
}

// group space no record names, in either store: what a punch can give back without losing a conversation
// the peers' stores, opened read-only the first time a record from there is read, over every peer directory at
// once: a peer that is itself a pool puts a record's groups on more than one of its devices, and a store over
// the record's directory alone answered "no group" for the rest. A directory that is gone, unreadable or
// another model's is a miss for what it held: nothing here creates, writes or punches in any of them
cache_pack_store * server_prompt_cache::peer_store(bool ckpt) {
    // built once, before the mover thread exists (open_peers()), so no two threads race the lazy init
    if (!peer_tried) {
        open_peer_stores();
    }

    if (ckpt) {
        return peer_ckpt_ok ? peer_ckpt.get() : nullptr;
    }

    return peer_rows_ok ? peer_rows.get() : nullptr;
}

// build the peers' stores and index their packs. The objects live as long as this cache: a store that could not be opened - the peer's directory is not there yet, it holds no packs - is opened again by the next refresh, and replacing it would leave the mover holding a freed store
void server_prompt_cache::open_peer_stores() {
    // the deduped list: a peer that is one of our own directories would open our packs a second time, and the groups in them would be two stores' worth of one conversation
    const auto peers = peer_dirs();

    if (!peer_rows) {
        peer_rows = std::make_unique<cache_pack_store>(peers, model_key, group_tokens > 0 ? group_tokens : 1,
                                                       1ull << 30, "pkp-", /*read_only*/ true);
        peer_rows->set_aliases(model_key_aliases);
        peer_rows->set_prefer(packs.get());
    }

    if (!peer_ckpt) {
        peer_ckpt = std::make_unique<cache_pack_store>(peers, model_key, 1, 1ull << 30, "pkc-", /*read_only*/ true);
        peer_ckpt->set_aliases(model_key_aliases);
        peer_ckpt->set_prefer(packs_ckpt.get());
    }

    std::string err;

    // open() rebuilds the index from the journals, the only thing that sees groups a peer appended to a pack this store already had
    peer_rows_ok = peer_rows->open(err);

    if (!peer_rows_ok) {
        SRV_INF(" - L2: the peers have no row store (%s)\n", err.c_str());
    }

    peer_ckpt_ok = peer_ckpt->open(err);

    peer_tried = true;
}

// bring the peers' stores up to date the cheap way: only the pack files that appeared and the journal bytes appended since the last look, not a replay of every journal
void server_prompt_cache::refresh_peer_stores(size_t & n_groups) {
    n_groups = 0;

    if (!peer_tried || !peer_rows_ok || !peer_ckpt_ok) {
        // never opened, or opened when the peer's directory was not there yet: only the full open retries that
        open_peer_stores();
        return;
    }

    std::string err;

    if (peer_rows) {
        n_groups += peer_rows->refresh(err);
    }

    if (peer_ckpt) {
        n_groups += peer_ckpt->refresh(err);
    }

    if (!err.empty()) {
        SRV_WRN(" - L2: refreshing the peers' stores: %s\n", err.c_str());
    }
}

size_t server_prompt_cache::bytes_reclaimable() const {
    size_t res = 0;

    if (packs && packs->seeded()) {
        res += packs->bytes_reclaimable();
    }
    if (packs_ckpt && packs_ckpt->seeded()) {
        res += packs_ckpt->bytes_reclaimable();
    }

    return res;
}

// punch the groups no record names any more, in both stores. returns the bytes the filesystem gave back, 0 when
// there is no store, the store has not been seeded (every group looks free at startup, and punching on that
// would delete a working server's conversations), or nothing was reclaimable
size_t server_prompt_cache::reclaim_packs() {
    size_t bytes    = 0;
    bool   deferred = false;

    if (packs && packs->seeded() && packs->bytes_reclaimable() > 0) {
        std::string err;
        const size_t got = packs->reclaim(err);

        deferred |= packs->reclaim_deferred();

        if (!err.empty()) {
            SRV_WRN(" - L2: reclaiming row groups: %s\n", err.c_str());
        }
        if (got > 0) {
            SRV_INF(" - L2: punched %.3f MiB of row groups no record names (%s)\n",
                    got / (1024.0 * 1024.0), packs->summary().c_str());
        }
        bytes += got;
    }

    if (packs_ckpt && packs_ckpt->seeded() && packs_ckpt->bytes_reclaimable() > 0) {
        std::string err;
        const size_t got = packs_ckpt->reclaim(err);

        deferred |= packs_ckpt->reclaim_deferred();

        if (!err.empty()) {
            SRV_WRN(" - L2: reclaiming checkpoint states: %s\n", err.c_str());
        }
        if (got > 0) {
            SRV_INF(" - L2: punched %.3f MiB of checkpoint states no record names (%s)\n",
                    got / (1024.0 * 1024.0), packs_ckpt->summary().c_str());
        }
        bytes += got;
    }

    // a pass was being written to the devices: the punch did not wait for it, and what it would have given back is
    // still there. The budget must know that, or it reads "nothing came back" and drops a conversation for it
    if (deferred) {
        SRV_INF("%s", " - L2: a pass is being written to the devices; the punch waits for the next pass\n");
    }

    reclaim_deferred_ = deferred;

    return bytes;
}

// make the entry's group list the one its record names, and the store's refcounts follow: the
// groups the entry named before it are free to punch once no other record holds them, the ones it names now are
// not. A record is what holds a group alive, so this is the only place the two change hands.
//
// The new list takes its references BEFORE the old one gives its own up. The two lists overlap in every growing
// conversation - its whole prefix is in both - and releasing first would leave those ids at zero references for as
// long as the two loops take. Nothing in the store tells that instant apart from a group nobody wants: a punch that
// runs in it (the writer thread runs one between jobs, and does not wait for this thread) hands back rows the record
// being installed names, and the conversation is unbootable from the disk from then on
size_t server_prompt_cache::set_entry_groups(server_prompt_cache_state & state, std::vector<cache_group_id> groups,
        std::vector<cache_group_id> draft_groups) {
    size_t missing = 0;

    if (packs) {
        // claim, then release: a list that names an id twice is one group's place in both, and ref() is counted
        for (const auto & g : groups) {
            missing += packs->ref(g) ? 0 : 1;
        }
        // the draft's rows sit in the same store, so they hold their groups alive the same way
        for (const auto & g : draft_groups) {
            missing += packs->ref(g) ? 0 : 1;
        }

        for (const auto & g : state.groups) {
            packs->unref(g);
        }
        for (const auto & g : state.draft_groups) {
            packs->unref(g);
        }

        if (missing > 0) {
            // the record names a group the store does not hold. It cannot be restored from, and the honest place to
            // say so is here, where the id that went missing can still be traced to the record that named it
            SRV_WRN(" - L2: the store holds %zu fewer group(s) than this record names; that record will not restore\n",
                    missing);
        }
    }

    state.groups       = std::move(groups);
    state.draft_groups = std::move(draft_groups);

    return missing;
}

// the same hand-over for the checkpoint states a record names, in the checkpoint store
void server_prompt_cache::set_entry_ckpt_groups(server_prompt_cache_state & state, std::vector<cache_group_id> ids) {
    if (packs_ckpt) {
        // claim before release, for the reason set_entry_groups gives
        size_t missing = 0;

        for (const auto & g : ids) {
            missing += packs_ckpt->ref(g) ? 0 : 1;
        }
        for (const auto & g : state.ckpt_groups) {
            packs_ckpt->unref(g);
        }

        if (missing > 0) {
            SRV_WRN(" - L2: the checkpoint store holds %zu fewer state(s) than this record names\n", missing);
        }
    }

    state.ckpt_groups = std::move(ids);
}

// [wear] a record that dies is the only namer of the states it named, so they become punchable - and the next record
// of the same conversation names those depths again from its own band, and pays a full state of bytes for each one
// they lost. Hand them to the successor instead: the state is then in the store when that record is staged, naming it
// costs nothing, and the pin lets go as soon as a record names the depth itself. Newest depths first, because the
// dense band a record names sits just below its own tip
void server_prompt_cache::hold_ckpt_trail(server_prompt_cache_state & state, const std::vector<cache_group_id> & ids) {
    if (packs_ckpt == nullptr || ckpt_trail_keep <= 0) {
        return;
    }

    for (const auto & g : ids) {
        bool covered = false;

        for (const auto & own : state.ckpt_groups) {
            if (own == g) {
                covered = true;
                break;
            }
        }
        if (!covered) {
            for (const auto & held : state.ckpt_trail) {
                if (held == g) {
                    covered = true;
                    break;
                }
            }
        }

        // already named by the successor, or no longer in the store: nothing to hold, and nothing of ours to unref
        if (covered || !packs_ckpt->ref(g)) {
            continue;
        }

        state.ckpt_trail.push_back(g);
    }

    while ((int) state.ckpt_trail.size() > ckpt_trail_keep) {
        size_t shallowest = 0;

        for (size_t i = 1; i < state.ckpt_trail.size(); i++) {
            if (state.ckpt_trail[i].key.pos_lo < state.ckpt_trail[shallowest].key.pos_lo) {
                shallowest = i;
            }
        }

        packs_ckpt->unref(state.ckpt_trail[shallowest]);
        state.ckpt_trail.erase(state.ckpt_trail.begin() + shallowest);
    }
}

// [wear] the row groups of the record that just died, claimed for the record that outranked it. A whole-state
// successor covers those rows inside its own file and names no window list, so the dead record was their only
// namer: the punch takes them, and the seat still writing this conversation - whose cursor names exactly those
// windows - finds them gone in write_through_groups()'s pin_missing check and re-extracts every one of them out of
// its own KV. That is the same rows written a second time, and the reason the punched bytes of row groups in
// production (darwin-0: 1.23 TB, darwin-1: 1.52 TB, over the lifetimes that print [l2-wear]) run past what the
// records landed by. A hold is a reference, not a copy: the windows held here are the ones that next record names
void server_prompt_cache::hold_row_trail(server_prompt_cache_state & state, const std::vector<cache_group_id> & ids) {
    if (packs == nullptr || wt_trail_keep <= 0 || ids.empty()) {
        return;
    }

    // the whole list or none of it: a cursor with a hole anywhere in its list restarts the whole list from window
    // 0, which is the rewrite this is here to prevent, so a truncated hold buys nothing
    if (ids.size() > (size_t) wt_trail_keep) {
        SRV_TRC(" - L2: %zu row group(s) of a superseded record are past --cache-tier-wt-trail-keep %d - left to "
                "the punch\n", ids.size(), wt_trail_keep);
        return;
    }

    std::vector<cache_group_id> held;

    for (const auto & g : ids) {
        if (!packs->ref(g)) {
            // the store no longer holds this window, so the list would have a hole in it: give back what this pass
            // claimed and hold nothing, which is what the tier did before the flag
            for (const auto & r : held) {
                packs->unref(r);
            }
            return;
        }
        held.push_back(g);
    }

    // the new list first, the old hold back after it: the lists of one conversation are nested prefixes, so a group
    // in both must never stand at zero references between the two steps - a punch runs on the writer thread
    for (const auto & g : state.wt_trail) {
        packs->unref(g);
    }

    state.wt_trail = std::move(held);
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::erase(std::list<server_prompt_cache_state>::iterator it,
                                                                          bool defer_unlink, bool keep_file) {
    if (it->loading) {
        // a caller is inside this entry, waiting for its write or installing it. Dropping it here frees what that
        // caller holds - the restore that picked a write-through entry whose own write had not landed yet. Marked
        // it is out of every picker, and swept as soon as the caller lets go
        it->dropped = true;
        return std::next(it);
    }

    if (it->from_peer) {
        // a peer's record is the peer's: this entry is a view of it, and dropping the view unlinks nothing and
        // touches no store of ours. Everything below is an owner's work
        return states.erase(it);
    }

    bool shared = false;

    if (it->spilled()) {
        // another entry naming this path keeps it alive: the write-through entry of a conversation and the one a
        // shutdown spill makes for the same tokens share it
        const int it_n   = it->n_tokens_indexed();
        for (const auto & other : states) {
            if (&other != &*it && other.spill_path == it->spill_path) {
                shared = true;
                break;
            }
            // [session-release] a deferred unlink runs after the writer's current job, which may be landing these
            // same tokens under this same name
            if (defer_unlink && &other != &*it && other.writing && !other.spilled() &&
                    (int) other.prompt.tokens.size() == it_n &&
                    entry_lcp(*it, other.prompt.tokens) == it_n) {
                shared = true;
                break;
            }
        }

        if (keep_file && !shared) {
            SRV_INF(" - L2: dropping the index entry of %d tokens, the record stays: %s\n", it_n, it->spill_path.c_str());
            foreign_bytes += it->spill_bytes;
        } else {
            SRV_INF(" - L2: dropping the file of %d tokens with the entry%s: %s\n",
                    it_n, shared ? " (kept: another entry names it)" : "",
                    it->spill_path.c_str());

            if (!shared && defer_unlink) {
                // the writer thread removes it between its jobs, ahead of any write queued after this
                bool queued = false;
                {
                    std::lock_guard<std::mutex> lk(l2_mtx);
                    if (side_unlink.size() < side_unlink_max) {
                        side_unlink.push_back(it->spill_path);
                        queued = true;
                    } else {
                        side_unlink_dropped++;
                    }
                }
                if (queued) {
                    side_kick();
                }
            } else if (!shared && !unlink_own(it->spill_path, "dropped with its entry")) {
                // the bytes leave this replica's budget either way, so a file that would not go is a record nothing
                // accounts for and nothing will ever read: say so, or the directory grows silently
                std::error_code ec;
                if (std::filesystem::exists(it->spill_path, ec)) {
                    SRV_WRN(" - L2: the file of %d tokens could not be removed (%s): it stays until the next start "
                            "indexes it\n", it_n, it->spill_path.c_str());
                }
            }
            if (!shared) {
                // [l2-wear] the file is going and no restore ever read it: the bytes the write bought nothing with.
                // The share above is the one case where the figure would be counted twice, once per entry naming it
                wear_record_erased(it->read_by_restore, it->spill_bytes);
                // [media-embd] the record is gone, so the rows it named are nobody's unless another record names them
                server_embd_drop_unreferenced();
            }
        }
    }

    // the record is gone, so the rows it named are nobody's. Nothing is punched here - the punch is
    // the disk budget's, in trim_disk() - but a group nobody names has to stop being counted as in use before
    // that happens, or reclaim would never find anything. A record kept on disk still names its groups
    const bool hold_refs = keep_file && !shared;
    if (packs && !it->groups.empty()) {
        if (!hold_refs) {
            for (const auto & g : it->groups) {
                packs->unref(g);
            }
        }
        it->groups.clear();
    }
    if (packs && !it->draft_groups.empty()) {
        if (!hold_refs) {
            for (const auto & g : it->draft_groups) {
                packs->unref(g);
            }
        }
        it->draft_groups.clear();
    }
    if (packs_ckpt && !it->ckpt_groups.empty()) {
        if (!hold_refs) {
            for (const auto & g : it->ckpt_groups) {
                packs_ckpt->unref(g);
            }
        }
        it->ckpt_groups.clear();
    }
    if (packs_ckpt && !it->ckpt_trail.empty()) {
        // held for a record that no longer exists: the conversation is leaving the tier, so there is nothing left to
        // hand them to and they are punchable again from here
        for (const auto & g : it->ckpt_trail) {
            packs_ckpt->unref(g);
        }
        it->ckpt_trail.clear();
    }
    if (packs && !it->wt_trail.empty()) {
        // the same, for the row groups --cache-tier-wt-trail-keep held across a supersession: nothing is punched here,
        // but from here they are nobody's and the budget's punch can take them back
        for (const auto & g : it->wt_trail) {
            packs->unref(g);
        }
        it->wt_trail.clear();
    }

    return states.erase(it);
}

// the one rung: shed the MTP draft state. It gives the RAM of the draft back and the entry still resumes where it
// did, but the record written from it carries no draft, and a draft's rows are only ever written by decoding the
// tokens they stand for - so the seat that restores it can never rebuild them, and speculation stays off there until
// the conversation is prefilled again (see prompt_load). Nothing else is sheddable: a checkpoint is the only state
// below an entry's tip, so thinning them leaves the next turn re-prefilling. --cache-tier-degrade-keep-draft (default on)
// therefore keeps the draft and lets the caller spill the entry instead, which costs a disk read and nothing else
bool server_prompt_cache::degrade(server_prompt_cache_state & state) {
    if (degrade_keep_draft) {
        return false;
    }

    if (!state.can_degrade()) {
        return false;
    }

    const size_t before = state.size();
    const int    from   = state.degrade_level;

    state.data.drft = common_state_buf();

    state.degrade_level++;

    const size_t after = state.size();
    if (after >= before) {
        // the rung had nothing to give; charge the level anyway so the ladder advances instead of spinning
        SRV_TRC(" - cache ladder: entry %d tokens at level %d -> %d freed nothing\n",
                (int) state.prompt.n_tokens(), from, state.degrade_level);
        return false;
    }

    std::string kept;
    for (const auto & c : state.prompt.checkpoints) {
        const auto & pins = state.prompt.pinned_n_tokens;
        const auto & turns = state.prompt.turn_start_n_tokens;
        kept += kept.empty() ? "" : " ";
        kept += std::to_string(c->n_tokens);
        kept += std::find(pins.begin(), pins.end(), c->n_tokens) != pins.end() ? "p" :
                std::find(turns.begin(), turns.end(), c->n_tokens) != turns.end() ? "t" : "";
    }
    SRV_INF(" - cache ladder: degraded entry (%d tokens) level %d -> %d, freed %.3f MiB, now %.3f MiB; checkpoints kept at [%s]\n",
            (int) state.prompt.n_tokens(), from, state.degrade_level,
            (before - after) / (1024.0 * 1024.0), after / (1024.0 * 1024.0), kept.c_str());

    // the file on disk holds the entry as it was mirrored, with the draft state this rung just dropped: the mirror
    // is stale, so forget it. The next mirror pass writes the degraded entry and a release before that spills it
    // whole, where a restored stale mirror would bring the dropped state back and double the entry's RAM
    if (state.spilled() && state.resident) {
        if (!state.from_peer) {
            unlink_own(state.spill_path, "a stale mirror of a degraded entry");
        }
        // a peer's entry keeps nothing of the peer's file either way: it is a view, and the view ends here
        state.spill_path.clear();
        state.spill_bytes = 0;
        // no record of this entry is left to read the checkpoint states back from, so what the header said about
        // them describes a file that is gone
        state.spilled_checkpoints.clear();
        state.spilled_ckpt_bytes.clear();
        state.spilled_ckpt_named.clear();
        SRV_INF(" - cache ladder: the mirror of the degraded entry (%d tokens) is stale, dropped; it is mirrored again on the next pass\n",
                (int) state.prompt.n_tokens());
    }

    return true;
}

// rung one of making room: shed fidelity before evicting anything. the victim is scored (deep_reuse, t_last_used,
// degrade_level), lowest first: a conversation that still holds its draft state sheds that before one that has
// already given it up, the oldest before the newest, and degrade_level spreads the loss within a class
bool server_prompt_cache::degrade_one() {
    auto best = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (!it->can_degrade() || is_keep(*it) || !it->prompt.delta_pins.empty()) {
            continue;
        }
        const bool better =
            best == states.end() ||
            (it->prompt.deep_reuse <  best->prompt.deep_reuse) ||
            (it->prompt.deep_reuse == best->prompt.deep_reuse && it->t_last_used <  best->t_last_used) ||
            (it->prompt.deep_reuse == best->prompt.deep_reuse && it->t_last_used == best->t_last_used && it->degrade_level < best->degrade_level);
        if (better) {
            best = it;
        }
    }

    if (best == states.end()) {
        return false;
    }

    // a rung that frees nothing still charges the level, so the next pass picks the next entry; falling
    // through to the spill here removed a full entry while its neighbours had every rung left
    const int level = best->degrade_level;
    return degrade(*best) || best->degrade_level != level;
}

bool server_prompt_cache::shed_checkpoints() {
    // only an entry whose record has landed and nobody's in-flight state: the copy this rung takes is read back out of
    // the file, and a resident entry never reads it, so for one of those the copy is not a second one
    auto best = states.end();
    size_t best_n = 0;

    for (auto it = states.begin(); it != states.end(); ++it) {
        if (is_keep(*it) || it->loading || it->writing || it->resident || !it->spilled()) {
            continue;
        }

        size_t n = 0;
        for (const auto & c : it->prompt.checkpoints) {
            const bool pinned = std::any_of(it->prompt.delta_pins.begin(), it->prompt.delta_pins.end(),
                    [&](const server_prompt_delta_pin & pin) { return pin.n_tokens == c->n_tokens; });
            n += !pinned && l2_ckpt_is_carried(*it, c->n_tokens) ? 1 : 0;
        }

        if (n == 0) {
            continue;
        }
        if (best == states.end() || it->t_last_used < best->t_last_used) {
            best   = it;
            best_n = n;
        }
    }

    if (best == states.end()) {
        return false;
    }

    SRV_INF(" - cache ladder: giving back the %zu checkpoint state(s) of the %d-token entry on disk (%s), the record carries them\n",
            best_n, best->prompt.n_tokens(), best->spill_path.c_str());

    // each depth it takes, and the bytes the record says it has for that depth: a depth dropped on 0 bytes is a
    // resume point no record can give back, which is what this line exists to make visible
    {
        std::string depths;
        for (const auto & c : best->prompt.checkpoints) {
            if (!l2_ckpt_is_carried(*best, c->n_tokens)) {
                continue;
            }
            uint64_t bytes = 0;
            for (size_t i = 0; i < best->spilled_checkpoints.size() && i < best->spilled_ckpt_bytes.size(); ++i) {
                if (best->spilled_checkpoints[i].n_tokens == c->n_tokens) {
                    bytes = best->spilled_ckpt_bytes[i];
                    break;
                }
            }
            depths += string_format("%s[n=%d, %llu B]", depths.empty() ? "" : " ", (int) c->n_tokens,
                    (unsigned long long) bytes);
        }
        SRV_INF(" - cache ladder: shed depths:%s\n", depths.c_str());
    }

    // what goes is a second copy: the restore that wants one reads it back out of the record (or the checkpoint
    // store it names) into this same list, so the entry keeps the depths it offers and loses only the wait. A depth
    // the record does not carry is not touched: that one is the only copy of a resume point
    l2_drop_carried_ckpts(best->prompt, [&](size_t, const std::shared_ptr<const common_prompt_checkpoint> & c) {
        const bool pinned = std::any_of(best->prompt.delta_pins.begin(), best->prompt.delta_pins.end(),
                [&](const server_prompt_delta_pin & pin) { return pin.n_tokens == c->n_tokens; });
        return !pinned && l2_ckpt_is_carried(*best, c->n_tokens);
    });

    return true;
}

// [budget] the rung past it: the checkpoint states no record can give back, taken from an entry whose record is
// already on disk. The conversation still restores, at its tip or at the nearest depth a record names; a client that
// diverges below what is left re-prefills from there. That is a latency cost the operator chooses, not a default
bool server_prompt_cache::shed_unwritten_ckpt() {
    if (!shed_unwritten) {
        return false;
    }

    auto best = states.end();
    size_t best_n = 0;
    size_t best_bytes = 0;

    for (auto it = states.begin(); it != states.end(); ++it) {
        // only an entry whose record has landed: before that its checkpoints are the state itself
        if (is_keep(*it) || !it->spilled() || it->writing || it->loading || it->dropped) {
            continue;
        }

        size_t n = 0;
        size_t bytes = 0;
        for (const auto & c : it->prompt.checkpoints) {
            const bool pinned = std::any_of(it->prompt.delta_pins.begin(), it->prompt.delta_pins.end(),
                    [&](const server_prompt_delta_pin & pin) { return pin.n_tokens == c->n_tokens; });
            if (pinned || l2_ckpt_is_carried(*it, c->n_tokens)) {
                continue;
            }
            n++;
            bytes += c->data_tgt.capacity() + c->data_dft.capacity() + c->data_spec.capacity();
        }

        if (n == 0) {
            continue;
        }
        if (best == states.end() || it->t_last_used < best->t_last_used) {
            best       = it;
            best_n     = n;
            best_bytes = bytes;
        }
    }

    if (best == states.end()) {
        return false;
    }

    SRV_WRN(" - cache ladder: dropping %zu checkpoint state(s) (%.3f MiB) of the %d-token entry on disk that no record carries; a resume below them now re-prefills\n",
            best_n, best_bytes / (1024.0 * 1024.0), (int) best->prompt.n_tokens());

    l2_drop_carried_ckpts(best->prompt, [&](size_t, const std::shared_ptr<const common_prompt_checkpoint> & c) {
        const bool pinned = std::any_of(best->prompt.delta_pins.begin(), best->prompt.delta_pins.end(),
                [&](const server_prompt_delta_pin & pin) { return pin.n_tokens == c->n_tokens; });
        return !pinned && !l2_ckpt_is_carried(*best, c->n_tokens);
    });

    return true;
}

// [budget] the cheap rung: an entry whose record already landed is a copy of a file, so its RAM goes before
// anything is degraded or written. Oldest first, up to `want` bytes and one entry at least; what it returns is
// what the host got back, which the deficit ladder spends against its own number
size_t server_prompt_cache::shed_recorded(size_t want) {
    std::vector<server_prompt_cache_state *> picked;

    for (auto & state : states) {
        // a partial entry's `main` is the state a span does not carry and its record names no sections: dropping
        // those buffers would leave an entry with nothing to read back
        if (is_keep(state) || !state.resident || !state.spilled() || state.writing || state.loading || state.dropped ||
                state.main_is_partial || !state.prompt.delta_pins.empty()) {
            continue;
        }
        picked.push_back(&state);
    }

    std::sort(picked.begin(), picked.end(), [](const server_prompt_cache_state * a, const server_prompt_cache_state * b) {
        return a->t_last_used < b->t_last_used;
    });

    size_t freed = 0;

    for (auto * state : picked) {
        if (freed >= want) {
            break;
        }

        const size_t own = state->data.main.capacity() + state->data.drft.capacity() + state->data.tail.capacity();

        state->data     = {};
        state->resident = false;
        // [index-view] the file is the state now: the entry keeps the hashes a match needs and not its token list
        l2_state_view(*state);

        // what RSS sees, not what the entry uses: the slab behind a 1 MiB state can be 4, and it goes back with it
        if (own > 0) {
            freed += own;

            SRV_INF(" - cache ladder: let go of the %.3f MiB a %d-token entry's record already holds (%s), oldest first\n",
                    own / (1024.0 * 1024.0), (int) state->prompt.n_tokens(), state->spill_path.c_str());
        }
    }

    return freed;
}

// the rungs in the order they cost a cache hit: the RAM of an entry a record already holds (a read, no fidelity,
// no write), then fidelity off a resident entry, then the LRU resident entry to disk, then the checkpoint copies a
// spent entry's record already holds, and last the resume points no record carries (--cache-tier-shed-unwritten-ckpt).
// Each of them is checked against the limit as it goes, because a spill frees nothing until its file lands and the
// pending queue has a bound: past it there is no room left to make
bool server_prompt_cache::evict_batch_one() {
    if (!ram_first) {
        return false;
    }

    const int64_t now = ggml_time_us();

    auto best      = states.end();
    bool best_idle = false;

    for (auto it = states.begin(); it != states.end(); ++it) {
        if (is_keep(*it) || !it->prompt.batch || !it->resident || it->writing || it->loading || it->dropped || it->preamble ||
                entry_held_by_sequence(it->uid) || !it->prompt.delta_pins.empty()) {
            continue;
        }
        const bool idle = batch_active_ms <= 0 || now - it->t_last_used > batch_active_ms * 1000;
        if (best == states.end() || (idle && !best_idle) ||
                (idle == best_idle && it->t_last_used < best->t_last_used)) {
            best      = it;
            best_idle = idle;
        }
    }

    if (best == states.end()) {
        return false;
    }

    // written before its RAM goes, or only released when its record already holds it: a dropped batch
    // conversation is a re-prefill when its session comes back
    if (!batch_drop && !disk_dir.empty()) {
        const bool had_file = best->spilled();
        if (spill(*best) > 0) {
            if (!had_file) {
                ram_evicted_written++;
                SRV_INF(" - L2: evicting %s batch conversation of %d tokens from RAM: written first\n",
                        best_idle ? "an idle" : "a running", best->prompt.n_tokens());
            }
            return true;
        }
        if (best->disk_covered < (int) best->prompt.tokens.size()) {
            return false; // not writable now (a write in flight, a partial entry): the interactive rungs go next
        }
    }

    const size_t bytes = best->size();
    ram_dropped++;
    ram_dropped_bytes += bytes;

    SRV_INF(" - L2: dropped %s batch conversation of %d tokens from RAM (%.3f MiB), %s\n",
            best_idle ? "an idle" : "a running", best->prompt.n_tokens(), bytes / (1024.0 * 1024.0),
            batch_drop ? "not written (--cache-tier-batch-drop)" : "the disk holds it");

    erase(best);
    return true;
}

static size_t l2_slab_bytes(size_t n);

server_prompt_cache_state * server_prompt_cache::readopt(const server_prompt & prompt, size_t state_size_tgt,
                                                          size_t state_size_dft) {
    if (!ram_first || !ram_tier || prompt.tokens.empty()) {
        return nullptr;
    }

    const auto match = [&](const server_prompt_cache_state & st) {
        return !st.resident && st.spilled() && !st.dropped && !st.broken && !st.loading && !st.from_peer &&
               st.groups.empty() && !st.main_is_partial && !st.preamble && st.spill_bytes > 0 &&
               st.n_tokens_indexed() == (int) prompt.tokens.size() && are_lora_equal(st.prompt.lora, prompt.lora) &&
               entry_lcp(st, prompt.tokens) == (int) prompt.tokens.size();
    };

    // a write of this prompt still on its way lands first: it is the file the entry will name
    for (auto & st : states) {
        if (st.writing && !st.resident && st.n_tokens_indexed() == (int) prompt.tokens.size() &&
                entry_lcp(st, prompt.tokens) == (int) prompt.tokens.size()) {
            wait_write(st);
            break;
        }
    }

    auto it = std::find_if(states.begin(), states.end(), match);
    if (it == states.end()) {
        return nullptr;
    }
    const uint64_t uid = it->uid;

    // shorter RAM copies of this conversation go, as they do for alloc(); the file this entry names stays
    supersede_contained(prompt);

    size_t ckpt_mapped = 0;
    size_t ckpt_size   = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        ckpt_size   += ckpt->size();
        ckpt_mapped += ckpt->data_tgt.capacity() + ckpt->data_dft.capacity() + ckpt->data_spec.capacity();
    }
    if (limit_size > 0 && state_size_tgt + state_size_dft + ckpt_size > limit_size) {
        return nullptr;
    }
    if (limit_size > 0) {
        const size_t need = l2_slab_bytes(state_size_tgt) + l2_slab_bytes(state_size_dft) + ckpt_mapped;
        make_room(need);
        if (size_mapped() + need > limit_size + pending_release_cap()) {
            return nullptr;
        }
    }

    // make_room can have taken the entry itself
    it = std::find_if(states.begin(), states.end(), [&](const server_prompt_cache_state & st) {
        return st.uid == uid && match(st);
    });
    if (it == states.end()) {
        return nullptr;
    }

    common_state_buf main;
    common_state_buf drft;
    try {
        main.resize(state_size_tgt);
        drft.resize(state_size_dft);
    } catch (const std::bad_alloc &) {
        return nullptr;
    }

    const std::string owner = it->prompt.owner;
    it->prompt              = prompt.clone();
    it->prompt.owner        = owner;
    it->prompt.t_unsaved_ms = 0;
    it->data.main           = std::move(main);
    it->data.drft           = std::move(drft);
    it->resident            = true;
    it->degrade_level       = 0;
    it->t_last_used         = ggml_time_us();

    SRV_INF(" - L2: %d tokens back in RAM beside their record (%.3f MiB), nothing written\n",
            prompt.n_tokens(), (state_size_tgt + state_size_dft) / (1024.0 * 1024.0));

    return &*it;
}

server_prompt_cache_state * server_prompt_cache::checkpoint_pick(int64_t now_ms, int64_t * unsaved_since) {
    server_prompt_cache_state * best = nullptr;
    int64_t                     best_t = 0;

    for (auto & st : states) {
        if (!st.resident || st.writing || st.spilled() || st.from_peer || st.loading || st.dropped ||
                st.main_is_partial || st.prompt.tokens.empty()) {
            continue;
        }
        const int64_t iv = disk_interval_for(st.prompt.batch);
        if (iv <= 0 || st.disk_covered >= (int) st.prompt.tokens.size()) {
            continue;
        }
        const int64_t t0 = st.prompt.t_unsaved_ms > 0 ? st.prompt.t_unsaved_ms : st.t_last_used / 1000;
        if (now_ms - t0 < iv) {
            continue;
        }
        if (best == nullptr || t0 < best_t) {
            best   = &st;
            best_t = t0;
        }
    }

    if (unsaved_since != nullptr) {
        *unsaved_since = best_t;
    }
    return best;
}

bool server_prompt_cache::checkpoint_one(int64_t now_ms) {
    if (!ram_first || disk_dir.empty() || !periodic_allowed(now_ms)) {
        return false;
    }

    // one write at a time: the pacing charges what it staged, and a queue would hide the rate
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        if (l2_in_flight > 0) {
            return false;
        }
    }

    int64_t best_t = 0;
    server_prompt_cache_state * best = checkpoint_pick(now_ms, &best_t);

    if (best == nullptr) {
        return false;
    }

    const size_t staged = spill(*best, /*release_ram*/ false, L2_WEAR_PERIODIC);
    if (staged == 0) {
        return false;
    }

    periodic_charge(now_ms, staged);
    SRV_INF(" - L2: checkpoint of %s conversation of %d tokens, unsaved for %.0f s (%.3f MiB), RAM keeps it\n",
            best->prompt.batch ? "a batch" : "an interactive", best->prompt.n_tokens(), (now_ms - best_t) / 1000.0,
            staged / (1024.0 * 1024.0));
    return true;
}

// MemAvailable now, or the test hook's figure (a file holding MiB); SIZE_MAX when neither can be read
static size_t l2_mem_available() {
    if (const char * hook = std::getenv("LLAMA_SERVER_MEMAVAILABLE_FILE")) {
        size_t mib = 0;
        if (FILE * f = std::fopen(hook, "r")) {
            const int n = std::fscanf(f, "%zu", &mib);
            std::fclose(f);
            if (n == 1) {
                return mib << 20;
            }
        }
    }
    size_t kib = 0;
    if (FILE * f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %zu kB", &kib) == 1) {
                break;
            }
        }
        std::fclose(f);
    }
    return kib ? kib << 10 : SIZE_MAX;
}

bool server_prompt_cache::free_memory_due(int64_t now_ms) const {
    if (!ram_first || min_free_bytes == 0 || limit_size_cfg == 0 || now_ms - t_free_check_ms < 1000) {
        return false;
    }
    return limit_size < limit_size_cfg || l2_mem_available() < min_free_bytes;
}

bool server_prompt_cache::follow_free_memory(int64_t now_ms) {
    if (!ram_first || min_free_bytes == 0 || limit_size_cfg == 0 || now_ms - t_free_check_ms < 1000) {
        return false;
    }
    t_free_check_ms = now_ms;

    const size_t avail = l2_mem_available();
    if (avail == SIZE_MAX) {
        return false;
    }

    // a step per second, so a short spike costs a step and not the tier
    const size_t step  = std::max<size_t>(limit_size_cfg / 16, 1ull << 20);
    const size_t floor = limit_size_cfg / 16;
    const double M     = 1024.0 * 1024.0;

    if (avail < min_free_bytes) {
        if (++n_low_free < 2) {
            return false;
        }
        const size_t from = std::min(limit_size, size_mapped());
        const size_t cut  = std::min(step, min_free_bytes - avail);
        const size_t to   = from > floor + cut ? from - cut : floor;
        if (to >= limit_size) {
            return false;
        }
        SRV_WRN(" - L2: %.0f MiB available under a %.0f MiB floor: RAM tier %.0f -> %.0f MiB\n",
                avail / M, min_free_bytes / M, limit_size / M, to / M);
        limit_size = to;
        make_room(0);
        common_state_buf_pool_set_cap(0); // the freed slabs go back to the host, not to the pool
        return true;
    }

    n_low_free = 0;
    const size_t margin = 2ull << 30;
    if (limit_size < limit_size_cfg && avail > min_free_bytes + margin) {
        const size_t to = std::min(limit_size_cfg, limit_size + std::min(step, avail - min_free_bytes - margin));
        SRV_INF(" - L2: %.0f MiB available: RAM tier %.0f -> %.0f MiB of %.0f\n", avail / M, limit_size / M, to / M,
                limit_size_cfg / M);
        limit_size = to;
    }
    return false;
}

bool server_prompt_cache::make_room(size_t need) {
    if (limit_size == 0 && ram_tier) {
        return false; // --cache-ram -1: no limit to serve
    }

    // with the RAM tier off, limit_size is 0 and the loop below evicts until nothing is mapped at all
    bool freed  = false;
    bool waited = false; // the in-flight write is waited for at most once per call

    // and there it waits for nothing: the pending queue's cap is a share of a RAM budget that is zero here, so
    // consulting it would read as "the writer holds all it can be handed" against an empty queue
    const size_t wait_cap = limit_size > 0 ? pending_release_cap() : 0;

    while (!states.empty() &&
           size_mapped() + need + pending_ckpt_bytes() > limit_size + std::min(pending_release_bytes(), wait_cap)) {
        // [ram-first] a batch conversation goes before any interactive one: idle ones first, then running ones
        if (ram_first) {
            if (wait_cap > 0 && pending_release_bytes() >= wait_cap) {
                break; // the writer holds all it can be handed
            }
            if (evict_batch_one()) {
                freed = true;
                continue;
            }
        }

        // first the RAM of an entry whose record already holds it: that copy costs a read at the next restore and
        // nothing else, where degrading costs fidelity and spilling costs a write
        if (shed_recorded(1) > 0) {
            freed = true;
            continue;
        }

        // the cheapest thing still moving: an entry whose record is mid-write. Landing it costs only the wait, and it
        // turns that entry into shed_recorded's candidate. Only while no seat is prefilling or generating: this runs on
        // the server thread, and the wait would stall every one of them for the length of the write
        if (!waited && seats_busy && seats_busy()) {
            waited = true;
            n_room_wait_skipped++;
        }
        if (!waited) {
            server_prompt_cache_state * inflight = nullptr;
            for (auto & st : states) {
                if (st.resident && st.writing && !is_keep(st) &&
                        (inflight == nullptr || st.t_last_used < inflight->t_last_used)) {
                    inflight = &st;
                }
            }
            if (inflight != nullptr) {
                waited = true;
                wait_write(*inflight); // the entry may not survive the poll: nothing below reads it back
                continue;
            }
        }

        auto it = lru_find_inactive_first(states, active_seconds, keep_entry);

        if (it != states.end()) {
            if (wait_cap > 0 && pending_release_bytes() >= wait_cap) {
                break; // the writer holds all it can be handed
            }

            if (degrade_one() || spill(*it)) {
                freed = true;
                continue;
            }

            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", it->size() / (1024.0 * 1024.0));

            erase(it);
            freed = true;
            continue;
        }

        // nothing resident is left to free: what the tier is still counting is checkpoint bytes a record already
        // holds, so give one entry's back and re-weigh rather than report a limit nothing can move
        if (shed_checkpoints()) {
            freed = true;
            continue;
        }

        // and the last thing it can give: a resume point no record carries. Off by default, because the next
        // divergence below the remaining depths re-prefills where a read would otherwise have resumed
        if (shed_unwritten_ckpt()) {
            freed = true;
            continue;
        }

        break;
    }

    return freed;
}

// whether two names are one directory
bool l2_same_directory(const std::string & a, const std::string & b) {
    const auto trim = [](std::string d) {
        while (!d.empty() && (d.back() == '/' || d.back() == '\\')) {
            d.pop_back();
        }

        return d;
    };

    const std::string ta = trim(a);
    const std::string tb = trim(b);

    if (ta == tb) {
        return true;
    }

    std::error_code ec_a;
    std::error_code ec_b;

    const auto pa = std::filesystem::weakly_canonical(ta, ec_a);
    const auto pb = std::filesystem::weakly_canonical(tb, ec_b);

    return !ec_a && !ec_b && pa == pb;
}

// the default permit when --cache-tier-wt-permit-mib is 0: a slice of the machine, bounded below so a small box
// still pipelines a write and above so a big one does not stage gigabytes per writer - and high enough that a
// deep conversation's rows fit, because a permit under them refuses the record and writes a dead whole copy
size_t server_prompt_cache_wt_permit_default() {
    const size_t mib = 1024ull * 1024ull;
#if !defined(_WIN32)
    const long pages   = sysconf(_SC_PHYS_PAGES);
    const long page_sz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) {
        const size_t phys = (size_t) pages * (size_t) page_sz;
        return std::min<size_t>(8192ull * mib, std::max<size_t>(128ull * mib, phys / 128));
    }
#endif
    return 128ull * mib;
}

// decide which checkpoints a spill file carries the state of, newest first, under the entry's byte budget and the
// count cap, and return the per-checkpoint sizes in header order (0 = metadata only). The newest one always: it is
// the resume point a restore wants. An older one is named - a header entry and no bytes - when the store already
// holds its state; when it does not, it is named only to be carried (`carry_missing`, --cache-tier-carry-ckpt-trail),
// because the grid moves with every pass and carrying four fresh states per record was 481 MiB of a 200k-token
// conversation's. Without the carry a record written by a replica whose store never saw a peer's states keeps the
// newest alone, and the client's next rewrite of the last turn diverges below it: a full re-prefill.
//
// `ckpt_tokens` is --cache-tier-ckpt-tokens: past `recorded_depth`, the depth of the newest state this conversation has
// already written, a new state is only taken every N tokens (0 = never with a record, -1 = with every one). A
// continuing conversation resumes from the newest state only (measured with --lv 4: 4 of 4 resumes at depth 0), so
// the positions in between are states nothing reads
// the checkpoint states' hashes, computed once per grouped write on a few threads. The selection, the stored-depth
// walk and the staging each name every state by its hash, and each hashed it again
namespace {
struct l2_ckpt_hashes {
    struct entry { size_t n; uint64_t hi, lo; };
    std::unordered_map<const uint8_t *, entry> by_ptr;
};
thread_local const l2_ckpt_hashes * l2_ckpt_hashes_cur = nullptr;
}

static void l2_ckpt_hash(const common_state_buf & d, size_t n, uint64_t & hi, uint64_t & lo) {
    if (l2_ckpt_hashes_cur != nullptr && n == d.size()) {
        const auto it = l2_ckpt_hashes_cur->by_ptr.find(d.data());
        if (it != l2_ckpt_hashes_cur->by_ptr.end() && it->second.n == n) {
            hi = it->second.hi;
            lo = it->second.lo;
            return;
        }
    }
    cache_pack_store::hash128(d.data(), n, hi, lo);
}

// [ckpt-tier] the id the checkpoint store keys a checkpoint's target state on: its depth and the hash over its
// bytes. A tiered state names the hash its descriptor carries instead of hashing an empty buffer
static void l2_ckpt_id(const common_prompt_checkpoint & c, cache_group_id & id) {
    id.key.pos_lo   = (llama_pos) c.n_tokens;
    id.key.n_window = 1;
    if (!c.data_tgt.empty()) {
        l2_ckpt_hash(c.data_tgt, c.data_tgt.size(), id.hash_hi, id.hash_lo);
    } else {
        id.hash_hi = c.tier_tgt.hi;
        id.hash_lo = c.tier_tgt.lo;
    }
}

// [ckpt-tier] whether the checkpoint store holds this state now: a resident state when the store already has it or a
// write of it is on its way, a tiered one when the bytes are in the index (its pin is ours, and a pin is not bytes)
static bool l2_ckpt_in_store(const common_prompt_checkpoint & c, cache_pack_store * store) {
    if (store == nullptr) {
        return false;
    }
    cache_group_id id;
    l2_ckpt_id(c, id);
    return c.tiered_tgt() ? store->exists(id) : store->exists_or_pinned(id);
}

// fills `out` with the hashes of the prompt's checkpoint states and makes it the one l2_ckpt_hash reads until the
// scope ends. The states must not change in that scope: the server thread is the only writer, and it is in here
struct l2_ckpt_hash_scope {
    l2_ckpt_hashes         memo;
    const l2_ckpt_hashes * prev;

    explicit l2_ckpt_hash_scope(const server_prompt & prompt) : prev(l2_ckpt_hashes_cur) {
        std::vector<const common_state_buf *> bufs;
        for (const auto & c : prompt.checkpoints) {
            const common_state_buf & d = c->data_tgt;   // const: the non-const data() detaches a shared state
            if (!d.empty() && memo.by_ptr.emplace(d.data(), l2_ckpt_hashes::entry{ d.size(), 0, 0 }).second) {
                bufs.push_back(&d);
            }
        }
        std::vector<l2_ckpt_hashes::entry> res(bufs.size());
        const auto hash_one = [&](size_t j) {
            res[j].n = bufs[j]->size();
            cache_pack_store::hash128(bufs[j]->data(), bufs[j]->size(), res[j].hi, res[j].lo);
        };
        const size_t n_threads = std::min<size_t>(bufs.size(), 8);
        if (n_threads <= 1) {
            for (size_t j = 0; j < bufs.size(); ++j) {
                hash_one(j);
            }
        } else {
            std::atomic<size_t>      next{0};
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t t = 0; t < n_threads; ++t) {
                workers.emplace_back([&]() {
                    for (size_t j = next++; j < bufs.size(); j = next++) {
                        hash_one(j);
                    }
                });
            }
            for (auto & w : workers) {
                w.join();
            }
        }
        for (size_t j = 0; j < bufs.size(); ++j) {
            memo.by_ptr[bufs[j]->data()] = res[j];
        }
        l2_ckpt_hashes_cur = &memo;
    }

    ~l2_ckpt_hash_scope() { l2_ckpt_hashes_cur = prev; }

    l2_ckpt_hash_scope(const l2_ckpt_hash_scope &) = delete;
    l2_ckpt_hash_scope & operator=(const l2_ckpt_hash_scope &) = delete;
};

// [tip-resume] a record whose states all sit at its tip, or that names none, cannot serve a request that ends there:
// a recurrent state resumes only where it was written. On by default, --no-cache-tier-tip-resume turns it off
static bool l2_tip_resume = true;
void server_prompt_cache_set_tip_resume(bool on) {
    l2_tip_resume = on;
}
// set by a writer whose record is not at the conversation's tip (a window boundary mid-prefill): nothing ends there
static thread_local bool l2_tip_resume_skip = false;

static std::vector<uint64_t> l2_select_ckpt_state_gated(const server_prompt & prompt, size_t budget, int max_ckpt,
        cache_pack_store * store, int ckpt_tokens, int recorded_depth, int * chosen_depth, bool carry_missing,
        int band_tokens, bool interval_names, bool carry_tip_ckpt);

// the selection below, then one resume point under the tip whatever the interval gate decided: the newest state
// below the record's last token, carried when the store lacks it. A request that ends at the tip (an identical
// resend, a prefill-only extension asked again) resumes there and computes only the tokens above it
static std::vector<uint64_t> l2_select_ckpt_state(const server_prompt & prompt, size_t budget, int max_ckpt,
        cache_pack_store * store, int ckpt_tokens = -1, int recorded_depth = 0, int * chosen_depth = nullptr,
        bool carry_missing = false, int band_tokens = 0, bool interval_names = false, bool carry_tip_ckpt = false) {
    std::vector<uint64_t> sizes = l2_select_ckpt_state_gated(prompt, budget, max_ckpt, store, ckpt_tokens, recorded_depth,
                                                             chosen_depth, carry_missing, band_tokens, interval_names,
                                                             carry_tip_ckpt);
    if (!l2_tip_resume || l2_tip_resume_skip || budget == 0 || max_ckpt <= 0 || sizes.empty()) {
        return sizes;
    }
    const int64_t tip = (int64_t) prompt.tokens.size();
    size_t i = 0;
    size_t best = sizes.size();
    size_t used = 0;
    int    carried = 0;
    for (const auto & c : prompt.checkpoints) {
        if (sizes[i] != 0) {
            used += sizes[i];
            carried++;
            if ((int64_t) c->n_tokens < tip) {
                return sizes;   // the record has a resume point below its tip already
            }
        }
        if (c->has_tgt() && (int64_t) c->n_tokens < tip && (!c->tiered_tgt() || l2_ckpt_in_store(*c, store)) &&
                (best == sizes.size() || c->n_tokens > std::next(prompt.checkpoints.begin(), best)->get()->n_tokens)) {
            best = i;
        }
        i++;
    }
    if (best == sizes.size()) {
        return sizes;
    }
    const size_t n = std::next(prompt.checkpoints.begin(), best)->get()->bytes_tgt();
    if (carried >= max_ckpt || used + n > budget) {
        return sizes;
    }
    sizes[best] = n;
    if (chosen_depth != nullptr) {
        *chosen_depth = std::max<int>(*chosen_depth, (int) std::next(prompt.checkpoints.begin(), best)->get()->n_tokens);
    }
    return sizes;
}

static std::vector<uint64_t> l2_select_ckpt_state_gated(const server_prompt & prompt, size_t budget, int max_ckpt,
        cache_pack_store * store, int ckpt_tokens, int recorded_depth, int * chosen_depth, bool carry_missing,
        int band_tokens, bool interval_names, bool carry_tip_ckpt) {
    // the checkpoints are a list, and the file indexes them by position, so walk it once into something the
    // sort can order. ascending, as stored - which is the order the header lists them in
    std::vector<const common_prompt_checkpoint *> ckpts;
    ckpts.reserve(prompt.checkpoints.size());
    for (const auto & c : prompt.checkpoints) {
        ckpts.push_back(c.get());
    }

    std::vector<uint64_t> sizes(ckpts.size(), 0);

    if (budget == 0 || max_ckpt <= 0) {
        return sizes;
    }

    // how far past what the conversation already holds a new state would be. A conversation whose newest state is
    // already at or above that distance carries nothing new, and its record names the states the store has
    //
    // [wear] a closed gate used to return an empty list, which stopped the *naming* too - and naming a state the
    // store already holds writes no bytes at all, so the interval cost a record its resume points for nothing.
    // --cache-tier-ckpt-interval-names keeps the naming and drops only the writing: nothing is carried, and a depth the
    // store lacks is left out of the record exactly as an off gate leaves it out
    bool naming_only = false;

    if (ckpt_tokens == 0) {
        if (!interval_names || store == nullptr) {
            return sizes;
        }
        naming_only = true;
    }
    if (!naming_only && ckpt_tokens > 0 && recorded_depth > 0) {
        int newest_depth = 0;
        for (const auto & c : ckpts) {
            newest_depth = std::max<int>(newest_depth, (int) c->n_tokens);
        }
        if (newest_depth - recorded_depth < ckpt_tokens) {
            if (!interval_names || store == nullptr) {
                return sizes;
            }
            naming_only = true;
        }
    }

    // with the gate closed, a state the store lacks is not carried either: the point of the gate is that no state
    // is written at this pass
    const bool carry = carry_missing && !naming_only;

    std::vector<size_t> order(ckpts.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return ckpts[a]->n_tokens > ckpts[b]->n_tokens;
    });

    size_t carried = 0;
    size_t used    = 0;
    bool   newest  = true;

    // the trail is a dense band then a ladder: every state within `band_tokens` of the newest (the tail pair a
    // divergence inside the last few tokens resumes from, and the grid points one span apart that a reader
    // prices in advance), then each older one at twice the distance of the last, then the deepest - which is the
    // only resume point a truncation deeper than the ladder has
    const int64_t newest_depth = ckpts.empty() ? 0 : (int64_t) ckpts[order.front()]->n_tokens;
    int64_t last_dist = 0;

    // [delta] carry the end-of-turn checkpoint when its last resident copy is leaving RAM, but never past a
    // closed checkpoint interval: the wear design caps a new state per record.
    if (carry_tip_ckpt && !naming_only && l2_tip_resume && !l2_tip_resume_skip && ckpt_tokens != 0 && !order.empty()) {
        const size_t i = order.front();
        const size_t n = ckpts[i]->bytes_tgt();
        if (sizes[i] == 0 && n > 0 && ckpts[i]->has_tgt() &&
                !(ckpts[i]->tiered_tgt() && !l2_ckpt_in_store(*ckpts[i], store)) &&
                (int) carried < max_ckpt && used + n <= budget) {
            sizes[i] = n;
            used     += n;
            carried++;
        }
    }

    // [fold-lineage] the rung a fold of this conversation resumes from, reserved before the band and the ladder
    // spend the budget near the tip. A pin is a depth the thinning may never take, and a record that carries no
    // state there loses it when the conversation leaves RAM - a restored conversation has no pin of its own, so
    // every fold below it re-prefills from 0 (production: 86 folds, 17M tokens, a donor record starting at 223237
    // against prompts that shared 25788, which is 512 MiB / 125.3 MiB a state spent inside the newest band).
    // Naming a state the store holds writes no bytes, so the reservation costs the conversation its states' bytes
    // once, and every later record pays budget for a rung it writes nothing for.
    if (!prompt.pinned_n_tokens.empty() || !prompt.delta_pins.empty()) {
        const auto named = [&](size_t i) {
            if (store == nullptr) {
                return false;
            }
            cache_group_id id;
            l2_ckpt_id(*ckpts[i], id);
            return l2_ckpt_in_store(*ckpts[i], store);
        };

        // the shared prefix moves by a few hundred tokens between folds, so the rung at the pin and the one under
        // it are both kept: a rung above a divergence is no resume point
        std::vector<int64_t> bands;
        if (!prompt.pinned_n_tokens.empty()) {
            bands.push_back(*std::min_element(prompt.pinned_n_tokens.begin(), prompt.pinned_n_tokens.end()));
        }
        for (const auto & pin : prompt.delta_pins) {
            bands.push_back(pin.n_tokens);
        }

        for (const int64_t band : bands) {
            size_t pay  = ckpts.size();   // the deepest rung at or below the pin: worth its bytes, once
            size_t name = ckpts.size();   // the one under that, as a name only

            for (size_t i = 0; i < ckpts.size(); i++) {
                if (!ckpts[i]->has_tgt()) {
                    continue;
                }
                if (ckpts[i]->n_tokens <= band && (pay == ckpts.size() || ckpts[i]->n_tokens > ckpts[pay]->n_tokens)) {
                    pay = i;
                }
            }
            for (size_t i = 0; pay != ckpts.size() && i < ckpts.size(); i++) {
                if (!ckpts[i]->has_tgt() || ckpts[i]->n_tokens >= ckpts[pay]->n_tokens) {
                    continue;
                }
                if (name == ckpts.size() || ckpts[i]->n_tokens > ckpts[name]->n_tokens) {
                    name = i;
                }
            }

            for (const size_t i : { pay, name }) {
                if (i == ckpts.size() || sizes[i] != 0) {
                    continue;
                }
                if (ckpts[i]->tiered_tgt() && !l2_ckpt_in_store(*ckpts[i], store)) {
                    continue;
                }
                const size_t n = ckpts[i]->bytes_tgt();

                // a reserved rung spends the budget and takes a slot like any rung the record carries: the record
                // stays inside --cache-tier-spill-checkpoint-mib, and what the fold costs is one state near the tip
                if ((int) carried >= max_ckpt || used + n > budget) {
                    continue;
                }

                // the rung under the pin is taken only where the store already holds it, never written for its own
                // sake; the pinned one is written where this pass writes states at all
                if (!named(i) && (i == name || naming_only || (store != nullptr && !carry))) {
                    continue;
                }
                sizes[i]  = n;
                used     += n;
                carried++;
            }
        }
    }

    for (const auto i : order) {
        const size_t n = ckpts[i]->bytes_tgt();
        if (n == 0 || !ckpts[i]->has_tgt()) {
            continue;
        }
        // [ckpt-tier] a tiered state the store no longer holds cannot be named: there are no bytes to write for it
        if (ckpts[i]->tiered_tgt() && !l2_ckpt_in_store(*ckpts[i], store)) {
            continue;
        }
        if (sizes[i] != 0) {
            newest = false;   // the reservation above took this one; it is not carried twice
            continue;
        }
        if ((int) carried >= max_ckpt || used + n > budget) {
            break;
        }

        const int64_t dist = newest_depth - (int64_t) ckpts[i]->n_tokens;

        if (!newest && band_tokens > 0) {
            if (dist <= (int64_t) band_tokens) {
                // inside the band: kept whatever its spacing
            } else if (last_dist == 0) {
                last_dist = dist;   // the first below the band opens the ladder
            } else if (dist < last_dist * 2) {
                continue;
            } else {
                last_dist = dist;
            }
        }

        if (store != nullptr && (!newest || naming_only)) {
            // a state the store holds is named, not carried: the id is the one the header would give it. One it
            // does not hold costs its bytes, which is why only --cache-tier-carry-ckpt-trail takes that trade
            cache_group_id id;
            l2_ckpt_id(*ckpts[i], id);

            // a state an earlier pass has promised but not landed yet counts as here: asking exists() here left a
            // state the store was about to hold out of this record's list, and a reader then resumed one depth higher
            if (!l2_ckpt_in_store(*ckpts[i], store) && !carry) {
                continue;
            }
        }

        newest    = false;
        sizes[i]  = n;
        used     += n;
        carried++;
    }

    // the deepest state goes whatever the ladder did: a divergence deeper than the last rung otherwise has no
    // state below it, and that is the case the report is about
    if (!order.empty()) {
        const size_t d  = order.back();
        const size_t dn = ckpts[d]->bytes_tgt();
        if (sizes[d] == 0 && dn > 0 && ckpts[d]->has_tgt() && (int) carried < max_ckpt && used + dn <= budget &&
                !(ckpts[d]->tiered_tgt() && !l2_ckpt_in_store(*ckpts[d], store))) {
            if (store != nullptr) {
                cache_group_id id;
                l2_ckpt_id(*ckpts[d], id);
                if (!store->exists(id) && !carry) {
                    return sizes;
                }
            }
            sizes[d] = dn;
        }
    }

    // which depth a state was taken at, so the caller can start counting the next interval from it
    if (chosen_depth != nullptr) {
        *chosen_depth = 0;
        for (size_t i = 0; i < sizes.size(); i++) {
            if (sizes[i] != 0) {
                *chosen_depth = std::max<int>(*chosen_depth, (int) ckpts[i]->n_tokens);
            }
        }
    }

    return sizes;
}

// [wear] the depth of the newest checkpoint whose state the store holds or is about to: where the interval of
// --cache-tier-ckpt-tokens counts from for a conversation that has no seat to remember it
static int l2_stored_ckpt_depth(const server_prompt & prompt, cache_pack_store * store) {
    int depth = 0;
    for (const auto & c : prompt.checkpoints) {
        if (!c->has_tgt() || c->n_tokens <= depth) {
            continue;
        }
        cache_group_id id;
        l2_ckpt_id(*c, id);
        if (l2_ckpt_in_store(*c, store)) {
            depth = (int) c->n_tokens;
        }
    }
    return depth;
}

// [wear] the same, asked of every record too: the seat's own list thins the states an older record wrote, and a
// state is this conversation's as long as its depth is inside the prefix the record shares with it
int server_prompt_cache::stored_ckpt_depth(const server_prompt & prompt) const {
    if (!packs_ckpt) {
        return 0;
    }

    int depth = l2_stored_ckpt_depth(prompt, packs_ckpt.get());

    for (const auto & st : states) {
        if (st.from_peer || st.dropped) {
            continue;
        }
        int top = 0;
        for (const auto & id : st.spilled_ckpt_named) {
            if (id.hash_hi != 0 || id.hash_lo != 0) {
                top = std::max<int>(top, id.key.pos_lo);
            }
        }
        if (top <= depth) {
            continue;
        }
        const int lcp = entry_lcp(st, prompt.tokens);
        for (const auto & id : st.spilled_ckpt_named) {
            if ((id.hash_hi != 0 || id.hash_lo != 0) && id.key.pos_lo <= lcp && id.key.pos_lo > depth) {
                depth = id.key.pos_lo;
            }
        }
    }

    return depth;
}

// the selected checkpoints' states, in the order the header lists their checkpoints. With a checkpoint store each
// state is named by its depth and its hash, and only the ones the store does not hold yet are copied for the
// writer to append: a state is written once however many records name it. Without one they go inline into the
// record's ckpt section, which is what unspill() slices by the sizes the header carried. copied, not aliased: the
// checkpoint objects are shared with the slot and the entry can be erased while this write is in flight.
// Returns how many checkpoint states went in
static size_t l2_stage_ckpt_state(const server_prompt & prompt, const std::vector<uint64_t> & sizes,
        cache_pack_store * store, server_prompt_cache::l2_write_job & job) {
    job.ckpt.clear();
    job.ckpt_named.assign(prompt.checkpoints.size(), cache_group_id());
    job.new_ckpt_states.clear();
    job.bytes_ckpt = 0;

    // the states are hundreds of MiB each and independent: hashed on a few threads, then named in order. A tiered
    // state already has its hash (the descriptor), so only the resident bytes are hashed here
    if (store != nullptr) {
        std::vector<size_t>                   todo;
        std::vector<const common_state_buf *> bufs(prompt.checkpoints.size(), nullptr);
        size_t                                k = 0;
        for (const auto & c : prompt.checkpoints) {
            if (k >= sizes.size()) {
                break;
            }
            if (sizes[k] != 0) {
                cache_group_id & id = job.ckpt_named[k];
                id.key.pos_lo   = (llama_pos) c->n_tokens;
                id.key.n_window = 1;
                if (c->tiered_tgt()) {
                    id.hash_hi = c->tier_tgt.hi;
                    id.hash_lo = c->tier_tgt.lo;
                } else {
                    todo.push_back(k);
                    bufs[k] = &c->data_tgt;
                }
            }
            k++;
        }

        // j is a position in todo, not a checkpoint index: the states that need hashing are the resident ones only
        const auto hash_one = [&](size_t j) {
            const size_t             k  = todo[j];
            const common_state_buf & d  = *bufs[k];
            cache_group_id &         id = job.ckpt_named[k];
            l2_ckpt_hash(d, d.size(), id.hash_hi, id.hash_lo);
        };

        const size_t n_threads = std::min<size_t>(todo.size(), 8);
        if (n_threads <= 1) {
            for (size_t j = 0; j < todo.size(); ++j) {
                hash_one(j);
            }
        } else {
            std::atomic<size_t>      next{0};
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t t = 0; t < n_threads; ++t) {
                workers.emplace_back([&]() {
                    for (size_t j = next++; j < todo.size(); j = next++) {
                        hash_one(j);
                    }
                });
            }
            for (auto & w : workers) {
                w.join();
            }
        }
    }

    size_t i         = 0;
    size_t n_carried = 0;
    for (const auto & c : prompt.checkpoints) {
        if (i >= sizes.size()) {
            break;
        }
        if (sizes[i] != 0) {
            const auto & d = c->data_tgt;

            if (store != nullptr) {
                const cache_group_id & id = job.ckpt_named[i];

                // a state an earlier pass is still writing is not written again: the same rule the selection uses,
                // and the one the "each state is written once" promise rests on. A checkpoint's state is immutable
                // once captured, so the job shares its payload instead of copying it
                if (!store->exists_or_pinned(id)) {
                    if (d.empty()) {
                        // [ckpt-tier] a tiered state the store no longer holds: no bytes to write, so the record
                        // leaves it out rather than name a state nothing can read
                        i++;
                        continue;
                    }
                    job.new_ckpt_states.emplace_back(id, l2_bytes(d, 0, d.size()));
                    job.bytes_ckpt += d.size();
                }
            } else {
                if (d.empty()) {
                    // [ckpt-tier] no store and no resident bytes: nothing inline to carry
                    i++;
                    continue;
                }
                job.ckpt.insert(job.ckpt.end(), d.data(), d.data() + d.size());
            }
            n_carried++;
        }
        i++;
    }

    return n_carried;
}

static size_t l2_sum(const std::vector<uint64_t> & sizes) {
    size_t res = 0;
    for (const auto n : sizes) {
        res += n;
    }
    return res;
}

// [spill-cost] the worth rule's constants, from Strata's SpillCost: a re-prefill has to cost more than this
// multiple of the disk round trip to be worth writing, the rates blend this far toward each new sample, and a
// prompt pass shorter than this is not a prefill rate (too much of it is fixed cost)
static constexpr double SPILL_COST_MARGIN       = 1.25;
static constexpr double SPILL_COST_ALPHA        = 0.3;
static constexpr int    SPILL_COST_MIN_PREFILL  = 512;
// a read or write shorter than this is not a rate: most of it is the call's own overhead
static constexpr size_t SPILL_COST_MIN_BYTES    = 4096;
// a refused entry is priced again only when a measured rate moves further than this
static constexpr double SPILL_COST_RATE_MARGIN  = 1.25;
static constexpr int64_t SPILL_BUDGET_WINDOW_US = 3600ll * 1000 * 1000;

static void spill_cost_blend(double & avg, uint64_t & n, double sample) {
    if (sample > 0.0 && sample < 1.0e300) {
        avg = n == 0 ? sample : avg * (1.0 - SPILL_COST_ALPHA) + sample * SPILL_COST_ALPHA;
        n++;
    }
}

// [spill-cost] the rates the worth gate prices a round trip with, learned from our own runs: prompt tokens per
// ms of prefill, and the bytes per ms a record write or a restore read took
void server_prompt_cache::spill_cost_saw_prefill(int n_tokens, double ms) {
    if (!spill_cost || n_tokens < SPILL_COST_MIN_PREFILL || ms <= 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lk(spill_cost_mtx);
    spill_cost_blend(spill_pref_tok_per_ms, spill_n_pref, (double) n_tokens / ms);
}

void server_prompt_cache::spill_cost_saw_write(size_t bytes, double ms) {
    if (!spill_cost || bytes < SPILL_COST_MIN_BYTES || ms <= 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lk(spill_cost_mtx);
    spill_cost_blend(spill_write_bytes_per_ms, spill_n_write, (double) bytes / ms);
}

void server_prompt_cache::spill_cost_saw_read(size_t bytes, double ms) {
    if (!spill_cost || bytes < SPILL_COST_MIN_BYTES || ms <= 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lk(spill_cost_mtx);
    spill_cost_blend(spill_read_bytes_per_ms, spill_n_read, (double) bytes / ms);
}

// [restore-price] one device directory's measured read rate: bytes per ms, blended toward each restore's own read
// so a device that got slow prices the restores it holds, and one that came back does too
void server_prompt_cache::note_device_read(const std::string & dir, size_t bytes, double ms) {
    if (dir.empty() || bytes < SPILL_COST_MIN_BYTES || ms <= 0.0) {
        return;
    }
    const double sample = (double) bytes / ms;
    std::lock_guard<std::mutex> lk(read_rate_mtx);
    auto & r = device_read_rate[dir];
    r.first  = r.second == 0 ? sample : r.first * 0.6 + sample * 0.4;
    r.second++;
}

// a restore that finished says what each device delivered and how long the rows took to come off them
void server_prompt_cache::note_stream_read_rate(cache_pack_store::stream & rows, double wall_ms) {
    if (wall_ms <= 0.0) {
        return;
    }
    for (const auto & d : rows.device_bytes()) {
        note_device_read(d.first, d.second, wall_ms);
    }
}

// [restore-price] estimated ms to read a record's own bytes at the rate each device that holds them measured.
// Devices read in parallel, so the slowest one bounds; the record's payload is one file, priced at the measured
// whole-restore read rate. 0 when nothing has been measured for a device that holds it
// (callers treat that as "not priced yet" and restore as before)
double server_prompt_cache::restore_read_eta_ms(const server_prompt_cache_state & st) {
    double fallback = 0.0;
    {
        std::lock_guard<std::mutex> lk(spill_cost_mtx);
        if (spill_n_read > 0) {
            fallback = spill_read_bytes_per_ms;
        }
    }

    cache_pack_store * rows = st.from_peer ? peer_store(false) : packs.get();
    std::map<std::string, size_t> by_dev;
    if (rows != nullptr) {
        for (const auto * list : { &st.groups, &st.draft_groups }) {
            std::map<std::string, size_t> one;
            if (list->empty() || !rows->bytes_by_device(*list, one)) {
                continue; // an unlocatable list cannot be priced, and prices nothing
            }
            for (const auto & d : one) {
                by_dev[d.first] += d.second;
            }
        }
    }

    double eta      = 0.0;
    double min_rate = 0.0;
    bool   any      = false;
    for (const auto & d : by_dev) {
        double r = 0.0;
        {
            std::lock_guard<std::mutex> lk(read_rate_mtx);
            const auto it = device_read_rate.find(d.first);
            if (it != device_read_rate.end()) {
                r = it->second.first;
            }
        }
        if (r <= 0.0) {
            r = fallback;
        }
        if (r <= 0.0) {
            return 0.0; // a device holding the record has no measured rate yet
        }
        eta = std::max(eta, (double) d.second / r);
        min_rate = min_rate <= 0.0 ? r : std::min(min_rate, r);
        any = true;
    }

    if (st.spill_bytes > 0) {
        const double r = fallback > 0.0 ? fallback : min_rate;
        if (r > 0.0) {
            eta += (double) st.spill_bytes / r;
            any = true;
        }
    }

    return any ? eta : 0.0;
}

// true when re-prefilling the entry costs more than SPILL_COST_MARGIN times the disk round trip of its bytes
bool server_prompt_cache::spill_cost_worth(int n_tokens, size_t bytes) {
    double pref = 0.0;
    double wr   = 0.0;
    double rd   = 0.0;
    {
        std::lock_guard<std::mutex> lk(spill_cost_mtx);
        pref = spill_pref_tok_per_ms;
        wr   = spill_write_bytes_per_ms;
        rd   = spill_read_bytes_per_ms;
    }
    if (pref <= 0.0 || wr <= 0.0 || rd <= 0.0) {
        return true;
    }
    const double reread_ms = (double) n_tokens / pref;
    const double trip_ms   = (double) bytes / wr + (double) bytes / rd;
    return reread_ms > SPILL_COST_MARGIN * trip_ms;
}

// [spill-cost] the identity of an entry: the head of its prompt names its conversation, the tail past that head
// and the length name the entry. A returning turn keeps the head and grows the length, which is a new entry
static uint64_t spill_entry_key_of(const server_tokens & tokens, int n, uint64_t * conv_out) {
    n = std::max(0, std::min(n, (int) tokens.size()));
    const int head = std::min(n, 512);
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < head; ++i) {
        h = (h ^ (uint64_t) (uint32_t) tokens[i]) * 1099511628211ull;
    }
    if (conv_out != nullptr) {
        *conv_out = h ^ ((uint64_t) head << 48);
    }
    for (int i = std::max(head, n - 64); i < n; ++i) {
        h = (h ^ (uint64_t) (uint32_t) tokens[i]) * 1099511628211ull;
    }
    return h ^ ((uint64_t) n * 0x9e3779b97f4a7c15ull);
}

// the entry the gates last refused on this thread, for a caller that skips the same write on later passes
static thread_local uint64_t spill_refused_key_tl = 0;

uint64_t server_prompt_cache::spill_refused_key_take() {
    const uint64_t key = spill_refused_key_tl;
    spill_refused_key_tl = 0;
    return key;
}

static bool spill_rate_moved(double was, double now) {
    if (was <= 0.0 || now <= 0.0) {
        return was != now;
    }
    const double hi = was > now ? was : now;
    const double lo = was > now ? now : was;
    return hi > lo * SPILL_COST_RATE_MARGIN;
}

// charge a granted write against the hour's budget. 0 = no budget. A write the remaining hour cannot hold is
// refused, as FastAsFuck's budget refuses rather than overspends
bool server_prompt_cache::spill_budget_take(size_t bytes) {
    if (spill_budget_bytes_h == 0) {
        return true;
    }
    const int64_t now = ggml_time_us();
    while (!spill_budget_hist.empty() && now - spill_budget_hist.front().first >= SPILL_BUDGET_WINDOW_US) {
        spill_budget_used -= std::min<uint64_t>(spill_budget_used, spill_budget_hist.front().second);
        spill_budget_hist.pop_front();
        spill_budget_epoch++;
    }
    if (spill_budget_used + bytes > spill_budget_bytes_h) {
        return false;
    }
    spill_budget_hist.emplace_back(now, (uint64_t) bytes);
    spill_budget_used += bytes;
    return true;
}

// [spill-cost] the three gates in one place: retention priority, the price of a re-prefill against the measured
// round trip, and the hour's write budget. A refusal is remembered per entry so the next pass asks nothing of the
// gates, and is counted by gate and logged at most once a minute, since a boundary the gate just refused is asked
// for again at the next one
bool server_prompt_cache::spill_write_ok(const server_tokens & tokens, int n_key, int n_tokens, size_t bytes,
        uint8_t retention) {
    if (!spill_cost) {
        return true;
    }
    uint64_t conv = 0;
    const uint64_t key = spill_entry_key_of(tokens, n_key, &conv);
    if (shutdown_flush) {
        // [shutdown-flush] the gates choose between writes, not whether an exiting process keeps its state: retention,
        // worth and budget do not speak here. What a pass refused for the very same key AND extent still holds, so a
        // conversation that never came back stays off the disk (test_cache_spill_cost); a refusal a mid-request
        // attempt recorded for a longer state does not (test_restore_install_keeps_cells). A tier with no RAM
        // (--cache-ram 0) has no other home for the conversation, so nothing of it would outlive the process and
        // the refusal does not hold
        if (!ram_tier) {
            return true;
        }
        return !spill_key_refused(key, retention, n_tokens);
    }
    if (spill_key_refused(key, retention)) {
        return false;
    }
    int gate = -1;
    if ((int) retention < spill_min_retention) {
        gate = L2_GATE_RETENTION;
    } else if (n_tokens > 0 && bytes > 0 && !spill_cost_worth(n_tokens, bytes)) {
        gate = L2_GATE_WORTH;
    } else if (bytes > 0) {
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(spill_cost_mtx);
            ok = spill_budget_take(bytes);
        }
        if (!ok) {
            gate = L2_GATE_BUDGET;
        }
    }
    if (gate < 0) {
        std::lock_guard<std::mutex> lk(spill_cost_mtx);
        spill_refusals.erase(key);
        return true;
    }

    {
        std::lock_guard<std::mutex> lk(spill_cost_mtx);
        if (spill_refusals.size() >= 8192) {
            spill_refusals.clear();
        }
        spill_refusal_entry r;
        r.conv_key     = conv;
        r.gate         = gate;
        r.n_tokens     = n_tokens;
        r.t_us         = ggml_time_us();
        r.budget_epoch = spill_budget_epoch;
        r.pref         = spill_pref_tok_per_ms;
        r.wr           = spill_write_bytes_per_ms;
        r.rd           = spill_read_bytes_per_ms;
        spill_refusals[key] = r;
    }
    spill_refused_key_tl = key;

    spill_refused[gate]   += bytes;
    spill_refused_n[gate] += 1;

    const int64_t now_us = ggml_time_us();
    if (spill_refused_log_us[gate] == 0 || now_us - spill_refused_log_us[gate] >= 60ll * 1000 * 1000) {
        spill_refused_log_us[gate] = now_us;
        static const char * const gates[] = { "retention below the offload threshold", "re-prefill cheaper than the round trip",
                                              "hourly write budget spent" };
        static_assert(sizeof(gates) / sizeof(gates[0]) == L2_GATE_COUNT, "a gate without a name");
        SRV_INF(" - L2: [spill-cost] %d tokens (%.3f MiB) not written (%s): %llu refused, %.3f MiB kept off the disk\n",
                n_tokens, bytes / (1024.0 * 1024.0), gates[gate],
                (unsigned long long) spill_refused_n[gate].load(), spill_refused[gate].load() / (1024.0 * 1024.0));
    }

    return false;
}

bool server_prompt_cache::spill_write_refused(const server_tokens & tokens, int n_key, uint8_t retention) {
    if (!spill_cost) {
        return false;
    }
    // the same rule spill_write_ok gives at shutdown: a refusal this key recorded for a state of this very extent
    // still holds there, one recorded for a longer or shorter state does not, and a tier with no RAM has no other
    // home for the conversation at exit
    const uint64_t key = spill_entry_key_of(tokens, n_key, nullptr);
    if (shutdown_flush && !ram_tier) {
        return false;
    }
    return spill_key_refused(key, retention, shutdown_flush ? n_key : -1);
}

bool server_prompt_cache::spill_key_refused(uint64_t key, uint8_t retention, int n_tokens) {
    if (!spill_cost) {
        return false;
    }
    std::lock_guard<std::mutex> lk(spill_cost_mtx);
    auto it = spill_refusals.find(key);
    if (it == spill_refusals.end()) {
        return false;
    }
    const spill_refusal_entry & r = it->second;
    // [shutdown-flush] a refusal recorded for a state of another extent is not an answer about this write: the
    // gates turn on the bytes and the tokens, and the extent is what moved between the two cuts
    if (n_tokens >= 0 && r.n_tokens > 0 && r.n_tokens != n_tokens) {
        return false;
    }
    bool stale = false;
    if (r.gate == L2_GATE_RETENTION) {
        stale = (int) retention >= spill_min_retention;
    } else if (r.gate == L2_GATE_WORTH) {
        stale = spill_rate_moved(r.pref, spill_pref_tok_per_ms) ||
                spill_rate_moved(r.wr, spill_write_bytes_per_ms) ||
                spill_rate_moved(r.rd, spill_read_bytes_per_ms);
    } else if (r.gate == L2_GATE_BUDGET) {
        stale = r.budget_epoch != spill_budget_epoch || ggml_time_us() - r.t_us >= SPILL_BUDGET_WINDOW_US;
    } else {
        stale = true;
    }
    if (stale) {
        spill_refusals.erase(it);
        return false;
    }
    spill_refused_key_tl = key;
    return true;
}

void server_prompt_cache::spill_refusal_forget(const server_tokens & tokens) {
    if (!spill_cost) {
        return;
    }
    uint64_t conv = 0;
    spill_entry_key_of(tokens, (int) tokens.size(), &conv);
    std::lock_guard<std::mutex> lk(spill_cost_mtx);
    for (auto it = spill_refusals.begin(); it != spill_refusals.end();) {
        if (it->second.conv_key == conv) {
            it = spill_refusals.erase(it);
        } else {
            ++it;
        }
    }
}

bool server_prompt_cache::disk_lora_ok(const server_prompt & prompt) const {
    if (prompt.lora == disk_lora) {
        return true;
    }
    static std::mutex            mtx;
    static std::set<std::string> said;
    std::lock_guard<std::mutex>  lock(mtx);
    if (said.size() >= 64) {
        said.clear();   // bounded: the line is said once per key per 64 distinct keys
    }
    if (said.insert(prompt.lora.key).second) {
        SRV_INF(" - L2: states made under LoRA config %s stay in RAM: the disk tier holds %s only\n",
                prompt.lora.c_str(), disk_lora.c_str());
    }
    return false;
}

// [pipeline-memory] the inline checkpoint copies a write job holds are bounded with the RAM the pending writes
// will release: one job of any size while nothing else holds a copy, then nothing past the cap
bool server_prompt_cache::l2_ckpt_copy_ok(size_t bytes) const {
    if (bytes == 0) {
        return true;
    }
    const size_t cur = l2_ckpt_inflight_bytes.load();
    if (cur == 0) {
        return true;
    }
    const size_t cap = limit_size > 0 ? pending_release_cap() : std::max<size_t>(wt_permit_bytes, 256ull << 20);
    return cap > 0 && cur + bytes <= cap;
}

size_t server_prompt_cache::spill(server_prompt_cache_state & state, bool release_ram, int trigger) {
    if (disk_dir.empty() || !disk_lora_ok(state.prompt)) {
        return 0;
    }

    if (state.from_peer) {
        return 0;   // a peer's record is not ours to write, and a view holds no tokens to name one with
    }

    if (state.main_is_partial) {
        // this entry's rows are in the packs and data.main is only the state a span cannot carry. Writing it
        // out as a v4 record would put that partial behind a header that promises the whole KV, a wrong answer
        // waiting for a restore. The file it already has is its complete representation
        SRV_DBG(" - L2: entry of %d tokens keeps its rows in the packs, no whole-state write\n",
                (int) state.prompt.n_tokens());
        return 0;
    }

    if (state.writing) {
        return 0; // a write is already in flight: the result arrives in poll_writes()
    }

    // [spill-cost] the idle clock asks every pass: a refusal this entry holds answers before the tier is searched
    // for a record covering it. Other callers keep the order below, since they read disk_covered after a refusal
    if (trigger == L2_WEAR_IDLE && !state.spilled() &&
            spill_write_refused(state.prompt.tokens, state.prompt.n_tokens(), state.prompt.retention)) {
        return 0;
    }

    // [wear] the disk already holds this conversation at least this deep: the copy in RAM repeats a state a record
    // has, and a restore of that record resumes as far. An entry holds a serialized state, not a sequence, so the
    // rows past it cannot be read out here - the release writes those, and this is the net for an older entry
    // a preamble entry is covered by every conversation that starts with it, and those serve it only through a
    // checkpoint they can lose: it gets its own record
    if (covered_release && !state.preamble) {
        const int n_cover = covered_by(state.prompt, &state).covered;

        // kept on the entry: an answer of "the disk holds it" does not change while the entry does, and the idle
        // clock would otherwise ask - and log - once per pass of the loop for it
        state.disk_covered = n_cover;

        if (n_cover >= (int) state.prompt.n_tokens()) {
            SRV_INF(" - L2: %d tokens of this conversation are already on disk, not writing the state again\n", n_cover);
            return 0;
        }
    }

    if (state.spilled()) {
        // already on disk (mirrored): eviction only drops the RAM copy. The file's size stands in for staged
        // bytes, so the caller sees the entry as handled
        if (release_ram && state.resident) {
            state.data.main = common_state_buf();
            state.data.drft = common_state_buf();
            state.resident  = false;
            // [index-view] the file is the state now: what the token list was for is its hashes
            l2_state_view(state);
            return state.spill_bytes;
        }
        return 0;
    }

    const size_t bytes = state.data.size();
    if (bytes == 0) {
        return 0;
    }

    // [spill-cost] a refusal this entry already earned is not rebuilt or priced again: only the conversation
    // returning, a move in the rates, or a new budget window asks again
    if (spill_write_refused(state.prompt.tokens, state.prompt.n_tokens(), state.prompt.retention)) {
        return 0;
    }

    // the tokens are needed twice: to name the file and to write its header. serializing once also means
    // an entry that cannot be serialized (media chunks without an mmproj) is dropped before any file exists
    std::vector<char> packed;
    try {
        packed = state.prompt.tokens.serialize();
    } catch (const std::exception & err) {
        SRV_WRN(" - L2: cannot serialize prompt tokens (%s), dropping entry instead\n", err.what());
        return 0;
    }

    // the header is built here, on the server thread, from the entry as it is now. the job takes the buffers as a
    // shared view (common_state_buf copies by refcount, it does not deep-copy) and the entry keeps its own until
    // the file lands, so an entry that is on its way to disk is still readable from RAM while the write runs
    if (!released.empty() && is_released(state.prompt)) {
        SRV_INF(" - L2: %d tokens of a conversation another box took over: not written\n", state.prompt.n_tokens());
        return 0;
    }

    auto job = std::make_shared<l2_write_job>();
    job->batch = state.prompt.batch;
    // [shard] a conversation another box owns goes there, deduped against what that box holds
    job->forward = forward_of(state.prompt);
    cache_pack_store * ckpt_dedup = job->forward.empty() ? packs_ckpt.get() : (packs_ckpt ? peer_store(true) : nullptr);
    job->path = (job->forward.empty() ? record_dir() : job->forward) + "/" +
                l2_spill_name(model_key, state.prompt.n_tokens(), packed);

    // the checkpoint states travel with the entry's own state, so the conversation this file describes has
    // somewhere below the tip to resume at after a restart
    // [wear] --cache-tier-ckpt-tokens holds here too: a long conversation's entry goes down once per turn, and the
    // interval counts from the newest state the store already holds for it
    const int ckpt_gate = ckpt_tokens > 0 && packs_ckpt ? ckpt_tokens : -1;
    const auto ckpt_bytes = l2_select_ckpt_state(state.prompt, spill_ckpt_bytes, spill_ckpt_max,
                                                  ckpt_dedup, ckpt_gate,
                                                  ckpt_gate > 0 ? stored_ckpt_depth(state.prompt) : 0,
                                                  nullptr, carry_ckpt_trail, ckpt_band_tokens,
                                                  ckpt_interval_names, release_ram);
    // [shutdown-flush] a record larger than the whole disk tier can never be kept: writing it would only have
    // trim_disk drop it again, so say why it is not written instead of spending the shutdown on it
    if (shutdown_flush && limit_disk > 0 && bytes + l2_sum(ckpt_bytes) > limit_disk) {
        SRV_WRN(" - L2: [shutdown] %d tokens (%.3f MiB) does not fit the disk tier limit (%.3f MiB): not written\n",
                (int) state.prompt.tokens.size(), (bytes + l2_sum(ckpt_bytes)) / (1024.0 * 1024.0),
                limit_disk / (1024.0 * 1024.0));
        return 0;
    }
    // [spill-cost] the write gates: an evicted, parked or idle entry that fails one stays in RAM (the caller drops
    // it or keeps it, as it does for any refusal) and is re-prefilled or rewritten later
    if (!spill_write_ok(state.prompt.tokens, state.prompt.n_tokens(), state.prompt.n_tokens(),
            bytes + l2_sum(ckpt_bytes), state.prompt.retention)) {
        return 0;
    }
    const uint32_t version = l2_record_version(packs_ckpt != nullptr, state_dtype);
    job->version        = version;
    job->n_ckpt_states = l2_stage_ckpt_state(state.prompt, ckpt_bytes,
                                              version >= L2_SPILL_VERSION_NAMED ? ckpt_dedup : nullptr, *job);
    if (!l2_ckpt_copy_ok(job->ckpt.size())) {
        SRV_INF(" - L2: %d tokens: the writer holds its inline checkpoint copies, the snapshot waits\n",
                (int) state.prompt.n_tokens());
        return 0;
    }

    // a reader takes a group list after the checkpoint metadata at every version from v5 on, so a whole-state
    // record at v7 or v8 carries an empty one
    static const std::vector<cache_group_id> no_groups;
    job->header         = l2_make_header(version, state, packed, ckpt_bytes, &no_groups, &job->ckpt_named);

    // what the entry can still say about its resume points once a shed takes their bytes out of RAM
    job->ckpt_meta  = l2_ckpt_meta_of(state.prompt);
    job->ckpt_sizes = ckpt_bytes;

    job->main = state.data.main;
    job->drft = state.data.drft;

    // [wear] the rows as the windows a seat would write them: a long conversation's next record names the windows
    // its last one wrote, and only the rows past them reach the disk. Whole when the blob cannot be split
    if (release_ram && spill_grouped && record_grouped && split_ctx && packs && group_tokens > 0 &&
            version >= L2_SPILL_VERSION_SECTIONS && state.prompt.n_tokens() >= group_tokens) {
        llama_context * ctx_t = split_ctx(false);
        llama_context * ctx_d = split_ctx(true);

        const common_state_buf & src_main = state.data.main;
        const common_state_buf & src_drft = state.data.drft;

        const bool draft_rows = ctx_d != nullptr && version >= L2_SPILL_VERSION_DRAFT &&
            llama_state_seq_span_supported(ctx_d) && !llama_state_seq_partial_has_rows(ctx_d);

        std::shared_ptr<llama_state_blob> b_tgt;
        std::shared_ptr<llama_state_blob> b_dft;

        // a draft context with no draft state is a degraded entry: it stays whole, as a restore expects of it
        if (ctx_t != nullptr && groups_enabled(ctx_t) && (ctx_d == nullptr) == src_drft.empty()) {
            b_tgt.reset(llama_state_blob_init(ctx_t, src_main.data(), src_main.size()), llama_state_blob_free);

            if (b_tgt && draft_rows) {
                b_dft.reset(llama_state_blob_init(ctx_d, src_drft.data(), src_drft.size()), llama_state_blob_free);
            }
        }

        if (b_tgt && (!draft_rows || b_dft)) {
            job->split_tgt      = std::move(b_tgt);
            job->split_dft      = std::move(b_dft);
            job->split_src_main = state.data.main;
            job->split_src_drft = state.data.drft;
            job->split_hdr.prompt = state.prompt.clone();
            job->split_packed   = std::move(packed);
            job->split_window   = group_tokens;
            job->split_media    = state.prompt.tokens.has_media();
            job->main = common_state_buf();
            if (draft_rows) {
                job->drft = common_state_buf();
            }
            job->header.clear();
        } else {
            SRV_INF(" - L2: the state of %d tokens cannot be split into row groups (%s), written whole\n",
                    (int) state.prompt.n_tokens(),
                    ctx_t == nullptr ? "no context" : !groups_enabled(ctx_t) ? "the model has no row groups"
                    : (ctx_d == nullptr) != src_drft.empty() ? "the draft state is gone" : "the blob did not index");
        }
    } else if (release_ram && spill_grouped && record_grouped && packs && group_tokens > 0) {
        SRV_INF(" - L2: the state of %d tokens is written whole (%s)\n", (int) state.prompt.n_tokens(),
                !split_ctx ? "no context" : version < L2_SPILL_VERSION_SECTIONS ? "record version" : "shorter than a window");
    }

    if (state.uid == 0) {
        state.uid = uid_next++;
    }
    job->uid         = state.uid;
    job->bytes       = bytes;
    job->release_ram = release_ram;
    job->n_tokens    = state.prompt.n_tokens();
    job->t_start     = ggml_time_us();
    job->trigger     = trigger;

    state.writing       = true;
    state.write_release = release_ram;
    entry_hold(state);
    job->holds_entry = true;
    const size_t staged = bytes + job->ckpt.size() + job->bytes_ckpt;
    l2_enqueue(std::move(job));
    return staged;
}

// [keep] a seat restored from a record holds only the states the restore read, and a state no record names is punched
// at the next start. So a rewrite also names the states its prefix's records name: names only, deepest first, within
// spill_ckpt_max and spill_ckpt_bytes
void server_prompt_cache::keep_prefix_ckpts(server_prompt & prefix, std::vector<uint64_t> & sizes, l2_write_job & job) const {
    if (!packs_ckpt || job.ckpt_named.size() != prefix.checkpoints.size() || sizes.size() != prefix.checkpoints.size()) {
        return;
    }

    int    n_named = 0;
    size_t used    = 0;
    for (const auto sz : sizes) {
        n_named += sz != 0;
        used    += sz;
    }

    struct kept {
        common_prompt_checkpoint meta;
        uint64_t                 size;
        cache_group_id           id;
    };
    std::vector<kept> cand;

    const size_t n = prefix.tokens.size();
    for (const auto & st : states) {
        if (st.dropped || st.broken || st.from_peer || st.spilled_ckpt_named.empty() ||
                (size_t) st.n_tokens_indexed() > n ||
                !are_lora_equal(st.prompt.lora, prefix.lora) ||
                entry_lcp(st, prefix.tokens) != st.n_tokens_indexed()) {
            continue;
        }
        for (size_t i = 0; i < st.spilled_ckpt_named.size() && i < st.spilled_checkpoints.size() &&
                           i < st.spilled_ckpt_bytes.size(); ++i) {
            const auto & id = st.spilled_ckpt_named[i];
            if ((id.hash_hi == 0 && id.hash_lo == 0) || st.spilled_ckpt_bytes[i] == 0 ||
                    st.spilled_checkpoints[i].n_tokens > (int64_t) n || !packs_ckpt->exists_or_pinned(id)) {
                continue;
            }
            cand.push_back({ st.spilled_checkpoints[i], st.spilled_ckpt_bytes[i], id });
        }
    }

    std::sort(cand.begin(), cand.end(), [](const kept & a, const kept & b) { return a.meta.n_tokens > b.meta.n_tokens; });

    std::vector<kept> add;
    for (const auto & c : cand) {
        if (n_named >= spill_ckpt_max || used + c.size > spill_ckpt_bytes) {
            break;
        }

        bool have = false;
        size_t i  = 0;
        for (const auto & ck : prefix.checkpoints) {
            if (ck->n_tokens == c.meta.n_tokens) {
                if (sizes[i] == 0) {
                    // the seat's own checkpoint at this depth was not selected: the record names the stored state
                    sizes[i]          = c.size;
                    job.ckpt_named[i] = c.id;
                    n_named++;
                    used += c.size;
                }
                have = true;
                break;
            }
            i++;
        }
        for (const auto & a : add) {
            have = have || a.meta.n_tokens == c.meta.n_tokens;
        }
        if (have) {
            continue;
        }

        add.push_back(c);
        n_named++;
        used += c.size;
    }

    if (add.empty()) {
        return;
    }

    // a metadata-only checkpoint for each kept state, in depth order with the seat's: the header lists them in this
    // order, and the entry keeps the names, never these objects
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> ckpts(prefix.checkpoints.begin(), prefix.checkpoints.end());
    std::vector<uint64_t>       sz    = sizes;
    std::vector<cache_group_id> named = job.ckpt_named;

    for (const auto & a : add) {
        auto m = std::make_shared<common_prompt_checkpoint>();
        m->n_tokens = a.meta.n_tokens;
        m->id_task  = a.meta.id_task;
        m->pos_min  = a.meta.pos_min;
        m->pos_max  = a.meta.pos_max;

        size_t at = 0;
        while (at < ckpts.size() && ckpts[at]->n_tokens < a.meta.n_tokens) {
            at++;
        }
        ckpts.insert(ckpts.begin() + at, std::move(m));
        sz.insert(sz.begin() + at, a.size);
        named.insert(named.begin() + at, a.id);
    }

    prefix.checkpoints.assign(ckpts.begin(), ckpts.end());
    sizes          = std::move(sz);
    job.ckpt_named = std::move(named);
    job.n_ckpt_states += add.size();

    SRV_INF(" - L2: the record keeps %zu checkpoint state(s) an earlier record of its prefix names\n", add.size());
}

// [recr-depth] a model with recurrent (or hybrid) state resumes from ONE position: the last position its memory
// holds. A record's cut has to be that position. Cut below it, the state the record carries has already seen the
// tokens the cut leaves out, so the restore installs a state whose pos_min is past the prefix it was matched with
// and the seat re-prefills everything it just read (production: `L2: restored 59392 tokens as 232 row groups`,
// then `full re-prefill: shared prefix 59392, cached 59392, pos_min 59492, 0 checkpoint(s)`, 94 s to the first
// token). False = the record must not be written: no restore could resume from it
static bool l2_recurrent_cut_ok(llama_context * ctx, llama_seq_id seq_id, int cut_pos, int n_tokens) {
    if (ctx == nullptr || cut_pos <= 0) {
        return true;
    }

    const llama_pos state_max = llama_memory_seq_pos_max(llama_get_memory(ctx), seq_id);
    if (state_max < 0 || (llama_pos) cut_pos - 1 >= state_max) {
        return true;
    }

    SRV_WRN(" - L2: a record of %d tokens (%d position(s)) ends below the recurrent state at position %d: not written, "
            "the seat it restored would re-prefill what it had just read\n", n_tokens, cut_pos, (int) state_max);
    return false;
}

// stage the state of a live sequence at `n_tokens` prompt tokens and queue it to the disk tier while the request
// is still running. unlike a spill the seat keeps its KV, so the job holds a copy and the entry this creates is
// only the index entry that names the file. 0 = skipped: the caller leaves its cursor where it is
size_t server_prompt_cache::write_through(const server_prompt & prompt, int n_tokens, llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id,
        int ckpt_tokens, int recorded_ckpt, int * chosen_ckpt, bool from_seat, int trigger) {
    // auto prices a grouped snapshot against its rows; a whole-state snapshot has no rows term to
    // price it against, so the default that means "on where it is cheap" means "off here". The seat save of a
    // context with no RAM tier is not a boundary decision and is not priced: it is the only write that shape has
    if (wt_auto && !from_seat) {
        return 0;
    }

    // write-through off means no snapshot per boundary. The one caller that still writes is the seat save of a
    // context with no RAM tier to hold the state, and it says so: no other path writes this shape with wt off
    if (disk_dir.empty() || (wt_tokens <= 0 && !from_seat) || n_tokens <= 0 ||
            n_tokens > (int) prompt.tokens.size() || !disk_lora_ok(prompt)) {
        return 0;
    }

    if (state_recurrent && !l2_recurrent_cut_ok(ctx_tgt, seq_id,
            prompt.tokens.has_media() ? (int) prompt.tokens.n_pos_of((size_t) n_tokens) : n_tokens, n_tokens)) {
        return 0;
    }

    if (spill_write_refused(prompt.tokens, n_tokens, prompt.retention)) {
        return 0;
    }

    server_prompt prefix;
    if (!l2_prefix_at(prompt, n_tokens, prefix)) {
        return 0;
    }

    std::vector<char> packed;
    try {
        packed = prefix.tokens.serialize();
    } catch (const std::exception & err) {
        SRV_WRN(" - L2: cannot serialize the write-through prompt (%s), skipping\n", err.what());
        return 0;
    }

    const size_t bytes_main =           llama_state_seq_get_size_ext(ctx_tgt, seq_id, state_flags());
    const size_t bytes_drft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, seq_id, state_flags()) : 0;
    const size_t bytes      = bytes_main + bytes_drft;

    if (bytes == 0) {
        return 0;
    }

    // the checkpoints the snapshot can resume from, sized before the permit is weighed: a
    // write-through copy carries the same checkpoint states an eviction would, so the permit has to cover
    // them too. they are what makes a snapshot restored after a restart resumable below its tip
    // [shard] --cache-tier-peer-whole: a conversation another box owns goes there, as a grouped record would, and what
    // that box holds is what is named
    const std::string forward    = peer_whole ? forward_of(prompt) : std::string();
    cache_pack_store * ckpt_dedup = forward.empty() ? packs_ckpt.get() : (packs_ckpt ? peer_store(true) : nullptr);

    l2_tip_resume_skip = n_tokens < (int) prompt.tokens.size();
    auto ckpt_bytes = l2_select_ckpt_state(prefix, spill_ckpt_bytes, spill_ckpt_max, ckpt_dedup,
                                                   ckpt_tokens, recorded_ckpt, chosen_ckpt, carry_ckpt_trail, ckpt_band_tokens,
                                                   ckpt_interval_names);
    l2_tip_resume_skip = false;
    const size_t bytes_all = bytes + l2_sum(ckpt_bytes);

    // [shutdown-flush] the disk tier has no room for a record this size: say so, the flush reports it
    if (shutdown_flush && limit_disk > 0 && bytes_all > limit_disk) {
        SRV_WRN(" - L2: [shutdown] %d tokens (%.3f MiB) does not fit the disk tier limit (%.3f MiB): not written\n",
                n_tokens, bytes_all / (1024.0 * 1024.0), limit_disk / (1024.0 * 1024.0));
        return 0;
    }

    // [spill-cost] the write gates: a pass whose snapshot one refuses stages nothing and is asked again at the
    // next boundary, which is what a returned 0 already means here
    if (!spill_write_ok(prompt.tokens, n_tokens, n_tokens, bytes_all, prompt.retention)) {
        return 0;
    }

    // the permit bounds what the writer may hold at once. a snapshot larger than the whole permit goes when
    // nothing else is staged - refusing it would switch write-through off for exactly the conversations it
    // is worth most to, and one oversized job is still one job
    if (wt_staged_bytes > 0 && wt_permit_bytes > 0 && wt_staged_bytes + bytes_all > wt_permit_bytes) {
        SRV_INF(" - L2: write-through skipped for %d tokens (%.3f MiB), permit full (%.3f / %.3f MiB staged)\n",
                n_tokens, bytes_all / (1024.0 * 1024.0), wt_staged_bytes / (1024.0 * 1024.0), wt_permit_bytes / (1024.0 * 1024.0));
        return 0;
    }

    auto job = std::make_shared<l2_write_job>();
    job->path    = (forward.empty() ? record_dir() : forward) + "/" + l2_spill_name(model_key, n_tokens, packed);
    job->through = true;
    job->batch   = prompt.batch;
    job->version = l2_record_version(packs_ckpt != nullptr, state_dtype);
    job->forward = forward;
    if (!forward.empty()) {
        job->seq = seq_id;
    }
    if (peer_whole) {
        job->release       = next_release;
        job->tip_adoptable = !next_release.owner.empty();
    }

    job->n_ckpt_states = l2_stage_ckpt_state(prefix, ckpt_bytes,
                                              job->version >= L2_SPILL_VERSION_NAMED ? ckpt_dedup : nullptr, *job);
    if (forward.empty() && job->version >= L2_SPILL_VERSION_NAMED) {
        keep_prefix_ckpts(prefix, ckpt_bytes, *job);
    }
    if (!l2_ckpt_copy_ok(job->ckpt.size())) {
        SRV_INF(" - L2: write-through skipped for %d tokens: the writer holds its inline checkpoint copies\n", n_tokens);
        return 0;
    }

    {
        server_prompt_cache_state hdr_state;
        hdr_state.prompt = prefix.clone();

        // a reader takes a group list after the checkpoint metadata at every version from v5 on, so a whole-state
        // record at v7 or v8 carries an empty one
        static const std::vector<cache_group_id> no_groups;
        job->header = l2_make_header(job->version, hdr_state, packed, ckpt_bytes, &no_groups, &job->ckpt_named);
    }

    job->ckpt_meta  = l2_ckpt_meta_of(prefix);
    job->ckpt_sizes = ckpt_bytes;

    try {
        job->main.resize(bytes_main);
        job->drft.resize(bytes_drft);
    } catch (const std::bad_alloc & err) {
        SRV_WRN(" - L2: cannot stage %.3f MiB for write-through (%s), skipping\n", bytes / (1024.0 * 1024.0), err.what());
        return 0;
    }

    llama_state_seq_get_data_ext(ctx_tgt, job->main.data(), bytes_main, seq_id, state_flags());
    if (bytes_drft > 0) {
        llama_state_seq_get_data_ext(ctx_dft, job->drft.data(), bytes_drft, seq_id, state_flags());
    }

    server_prompt_cache_state state;
    state.prompt      = std::move(prefix);
    state.resident    = false;
    state.writing     = true;
    state.uid         = uid_next++;
    state.t_last_used = ggml_time_us();
    state.sessions    = state.prompt.sessions;
    entry_sessions_trim(state, false);

    // the entry keeps the resume points the file carries as metadata and none of their bytes: it is born
    // non-resident, so no picker can ever evict it, and a tier of these counted copies nothing could free. A copy of
    // a state the record does not carry is a second copy too - nothing reads it back - so it goes with the rest
    l2_set_spilled_ckpts(state, job->ckpt_meta, job->ckpt_sizes, job->ckpt_named);
    state.prompt.checkpoints.clear();

    states.push_back(std::move(state));
    sessions_trim_global();

    entry_hold(states.back());   // the entry lives for as long as the write of its record does
    job->holds_entry = true;
    job->uid      = states.back().uid;
    job->bytes    = bytes;
    job->n_tokens = n_tokens;
    job->t_start  = ggml_time_us();
    job->trigger  = trigger;

    // charged what was staged: a checkpoint state the store already holds copied nothing
    const size_t bytes_staged = bytes + job->ckpt.size() + job->bytes_ckpt;

    wt_staged_bytes += bytes_staged;
    l2_enqueue(std::move(job));

    // the tier can be over its limit for a reason no entry here caused (a restore repopulating one), and a snapshot
    // lands mid-prefill with no update() after it: the rungs run here too, so this call returns with the tier in hand
    make_room(0);

    return bytes_staged;
}

// open the group store over the cache directory, for this model. Called once at startup when
// --cache-tier-group-tokens is set; a store that cannot be opened is a logged failure and write-through stays on
// the whole-state path - a server that refuses to start over a missing pack directory is the worse failure
bool server_prompt_cache::open_packs(std::string & err) {
    if (disk_dir.empty() || group_tokens <= 0) {
        err = "row groups need a cache directory (--slot-save-path) and a positive --cache-tier-group-tokens";
        return false;
    }

    // test hook: a small pack cap makes the placement visible at test scale, since a pack otherwise holds a GiB
    size_t pack_max = 1ull << 30;
    if (const char * cap = std::getenv("LLAMA_SERVER_L2_PACK_MAX_MIB")) {
        pack_max = std::max<size_t>(1, (size_t) std::atoi(cap)) << 20;
    }

    packs = std::make_unique<cache_pack_store>(own_dirs(), model_key, group_tokens, pack_max);
    packs->set_aliases(model_key_aliases);

    if (!packs->open(err)) {
        packs.reset();
        return false;
    }

    SRV_INF(" - L2: %s\n", packs->summary().c_str());

    // [l2-reserve] the buffer the blocking installs read through, made now and never grown. A group that fits it is
    // read whole into it; a larger group is read through it in pieces (install_group_pieces) and never held whole
    {
        size_t mib = 8;
        if (const char * env = std::getenv("LLAMA_SERVER_L2_RESERVE_MIB")) {
            mib = (size_t) std::max(1, std::atoi(env));
        }
        reserve_slot = mib << 20;
        // test hook: in bytes, so a test model's groups can be larger than the reserve
        if (const char * env = std::getenv("LLAMA_SERVER_L2_RESERVE_BYTES"); env != nullptr && *env != '\0') {
            reserve_slot = (size_t) std::max(1LL, std::atoll(env));
        }
        reserve_pool = std::make_unique<cache_buf_pool>(1, reserve_slot);
        SRV_INF(" - L2: reserve for the blocking installs: one buffer of %zu KiB\n", reserve_pool->max_idle_bytes() >> 10);
    }

    return true;
}

// the checkpoint store over the same directory: its own file prefix keeps its packs and journals apart from the
// row groups', and its window is one position, the checkpoint's depth. A store that cannot be opened is a
// logged failure and records carry their checkpoint states inline, as they did before v8
bool server_prompt_cache::open_ckpt_store(std::string & err) {
    if (disk_dir.empty()) {
        err = "checkpoint states need a cache directory (--slot-save-path)";
        return false;
    }
    // test hook: the inline checkpoint path, as a box whose checkpoint store failed to open runs it
    if (const char * e = std::getenv("LLAMA_SERVER_CKPT_STORE"); e != nullptr && std::atoi(e) == 0) {
        err = "disabled by LLAMA_SERVER_CKPT_STORE=0";
        return false;
    }

    packs_ckpt = std::make_unique<cache_pack_store>(own_dirs(), model_key, 1, 1ull << 30, "pkc-");
    packs_ckpt->set_aliases(model_key_aliases);

    if (!packs_ckpt->open(err)) {
        packs_ckpt.reset();
        return false;
    }

    SRV_INF(" - L2: checkpoint store: %s\n", packs_ckpt->summary().c_str());

    return true;
}

// [ckpt-tier] move a checkpoint's target state to the checkpoint store and give its arena slab back. The store is
// content-addressed, so a state a record already wrote is named rather than written again. A state the store lacks
// is staged on the writer thread (a job of its own, no record): the checkpoint stays resident until the write lands,
// so a cut that arrives in between reads the resident bytes. Server thread only
bool server_prompt_cache::tier_ckpt(const std::shared_ptr<const common_prompt_checkpoint> & cp, bool allow_write) {
    if (!ckpt_tier_on() || !cp || cp->data_tgt.empty() || cp->tier_pending) {
        return false;
    }
    common_prompt_checkpoint * c = const_cast<common_prompt_checkpoint *>(cp.get());
    const size_t n = c->data_tgt.size();
    if (n == 0) {
        return false;
    }
    // [ckpt-tier] a state the store lacks is a checkpoint-state write like any record's: the cadence of
    // --cache-tier-ckpt-tokens decides whether one is due, and a disk over its budget keeps its records instead.
    // Both are checked before the state is hashed, so a refused state costs nothing until it is due
    if (!allow_write) {
        return false;
    }
    if (limit_disk > 0) {
        const size_t used = disk_size() + ckpt_tier_pending_bytes.load();
        if (used + n > limit_disk) {
            return false;
        }
    }
    cache_group_id id;
    id.key.pos_lo   = (llama_pos) c->n_tokens;
    id.key.n_window = 1;
    cache_pack_store::hash128(c->data_tgt.data(), n, id.hash_hi, id.hash_lo);

    if (packs_ckpt->exists(id)) {
        // the store holds it (a record named it, or a pass wrote it): the slab goes now, and the store entry is pinned
        // for as long as the checkpoint lives, since no record may name it yet
        c->tier_set(id.hash_hi, id.hash_lo, n);
        if (ckpt_tier_pins.insert(id).second) {
            packs_ckpt->pin({ id });
        }
        n_ckpt_tiered++;
        bytes_ckpt_tiered += n;
        return true;
    }
    const int64_t now = ggml_time_ms();
    if (c->tier_retry_ms != 0 && now < c->tier_retry_ms) {
        return false;
    }

    auto job = std::make_shared<l2_write_job>();
    job->ckpt_only   = true;
    job->groups_only = true;   // the state is the whole job: no record, no file
    job->trigger     = L2_WEAR_CKPT_TIER;
    job->tier_ckpt   = cp;
    job->tier_id     = id;
    job->tier_n      = n;
    job->ckpt_named  = { id };   // l2_enqueue pins it; poll_writes keeps the pin when the bytes land
    job->new_ckpt_states.emplace_back(id, l2_bytes(c->data_tgt, 0, n));
    job->t_start     = ggml_time_us();
    c->tier_pending  = true;
    ckpt_tier_pending_bytes += n;
    l2_enqueue(std::move(job));
    return true;
}

// [ckpt-tier] the deepest state of this prompt the checkpoint store holds, for the tier pass's write cadence: the
// tiered descriptors carry their hash, so the lookup hashes no state bytes
int server_prompt_cache::ckpt_stored_depth(const server_prompt & p, int hint) const {
    int depth = hint;
    if (packs_ckpt == nullptr) {
        return depth;
    }
    for (const auto & c : p.checkpoints) {
        if (!c->tiered_tgt() || (int) c->n_tokens <= depth) {
            continue;
        }
        cache_group_id id;
        id.key.pos_lo   = (llama_pos) c->n_tokens;
        id.key.n_window = 1;
        id.hash_hi      = c->tier_tgt.hi;
        id.hash_lo      = c->tier_tgt.lo;
        if (packs_ckpt->exists(id)) {
            depth = (int) c->n_tokens;
        }
    }
    return depth;
}

// [ckpt-tier] whether the store still holds this tiered state's bytes: the descriptor carries the hash
bool server_prompt_cache::ckpt_tier_holds(const common_prompt_checkpoint & c) const {
    if (packs_ckpt == nullptr || !c.tiered_tgt()) {
        return false;
    }
    cache_group_id id;
    id.key.pos_lo   = (llama_pos) c.n_tokens;
    id.key.n_window = 1;
    id.hash_hi      = c.tier_tgt.hi;
    id.hash_lo      = c.tier_tgt.lo;
    return packs_ckpt->exists(id);
}

// [shutdown] the checkpoint-tier writes still queued are arena relief, and the arena is freed with the process: the
// flush writes the states its records need out of the bytes still resident, so a queued state copy is dropped
// rather than waited for. Server thread only, before the flush starts
void server_prompt_cache::drop_queued_tier_writes() {
    std::vector<std::shared_ptr<l2_write_job>> dropped;
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        for (auto it = l2_queue.begin(); it != l2_queue.end(); ) {
            if ((*it)->ckpt_only) {
                dropped.push_back(std::move(*it));
                it = l2_queue.erase(it);
                l2_in_flight--;
            } else {
                ++it;
            }
        }
    }
    if (dropped.empty()) {
        return;
    }
    std::vector<cache_group_id> unpin;
    for (auto & job : dropped) {
        const uint64_t cur = ckpt_tier_pending_bytes.load();
        ckpt_tier_pending_bytes = cur > job->tier_n ? cur - job->tier_n : 0;
        if (packs_ckpt != nullptr) {
            unpin.insert(unpin.end(), job->ckpt_named.begin(), job->ckpt_named.end());
        }
        if (auto cp = job->tier_ckpt) {
            // the bytes are still in the arena: the state is resident again for the flush's record to carry
            const_cast<common_prompt_checkpoint *>(cp.get())->tier_pending = false;
        }
    }
    if (packs_ckpt != nullptr) {
        packs_ckpt->unpin(unpin);
    }
    l2_cv.notify_all();
    SRV_INF(" - L2: [ckpt-tier] dropped %zu queued checkpoint-state write(s) at shutdown\n", dropped.size());
}

// [ckpt-tier] read a tiered checkpoint's target state back into an arena buffer. The hash is verified by the store;
// an arena with no room throws common_state_buf_full before a byte is read, and nothing here falls back to malloc
bool server_prompt_cache::ckpt_read_back(const common_prompt_checkpoint & c, common_state_buf & out, std::string & err) {
    if (!c.data_tgt.empty()) {
        return true;   // resident: the caller reads c.data_tgt
    }
    if (!c.tier_tgt.valid()) {
        err = "the checkpoint carries no state";
        return false;
    }
    if (packs_ckpt == nullptr) {
        err = "no checkpoint store is open";
        return false;
    }
    const size_t n = (size_t) c.tier_tgt.n;
    out.resize(n);
    cache_group_id id;
    id.key.pos_lo   = (llama_pos) c.n_tokens;
    id.key.n_window = 1;
    id.hash_hi      = c.tier_tgt.hi;
    id.hash_lo      = c.tier_tgt.lo;
    std::vector<cache_group_id>  ids  { id };
    std::vector<cache_group_dst> dsts { cache_group_dst{ out.data(), n, out.capacity() } };
    const int64_t t0 = ggml_time_us();
    packs_ckpt->read_many_into(ids, dsts, err);
    if (!err.empty()) {
        out.clear();
        out.shrink_to_fit();
        n_ckpt_readback_fail++;
        return false;
    }
    const int64_t us = ggml_time_us() - t0;
    n_ckpt_readback++;
    bytes_ckpt_readback += n;
    us_ckpt_readback += (uint64_t) (us > 0 ? us : 0);
    return true;
}

// [ckpt-tier] make a tiered checkpoint resident again (its pin moved onto it): read the state back and attach it.
// Throws common_state_buf_full when the arena has no room; the caller leaves it tiered and asks again later
bool server_prompt_cache::ckpt_make_resident(const std::shared_ptr<const common_prompt_checkpoint> & cp, std::string & err) {
    if (packs_ckpt == nullptr || !cp || !cp->tiered_tgt()) {
        return false;
    }
    common_prompt_checkpoint * c = const_cast<common_prompt_checkpoint *>(cp.get());
    const uint64_t hi = c->tier_tgt.hi, lo = c->tier_tgt.lo, n = c->tier_tgt.n;
    c->data_tgt.resize((size_t) n);
    cache_group_id id;
    id.key.pos_lo   = (llama_pos) c->n_tokens;
    id.key.n_window = 1;
    id.hash_hi      = hi;
    id.hash_lo      = lo;
    std::vector<cache_group_id>  ids  { id };
    std::vector<cache_group_dst> dsts { cache_group_dst{ c->data_tgt.data(), (size_t) n, c->data_tgt.capacity() } };
    const int64_t t0 = ggml_time_us();
    packs_ckpt->read_many_into(ids, dsts, err);
    if (!err.empty()) {
        c->data_tgt.clear();
        c->data_tgt.shrink_to_fit();
        n_ckpt_readback_fail++;
        return false;
    }
    c->tier_clear();
    const int64_t us = ggml_time_us() - t0;
    n_ckpt_readback++;
    bytes_ckpt_readback += n;
    us_ckpt_readback += (uint64_t) (us > 0 ? us : 0);
    return true;
}

// [ckpt-tier] the store entries the live checkpoints still keep tiered stay pinned; the ones no live checkpoint names
// any more are let go, so the disk budget can take their bytes back
void server_prompt_cache::ckpt_tier_sync(const std::vector<cache_group_id> & desired) {
    if (packs_ckpt == nullptr) {
        return;
    }
    std::vector<cache_group_id> drop;
    for (const auto & id : ckpt_tier_pins) {
        if (std::find(desired.begin(), desired.end(), id) == desired.end()) {
            drop.push_back(id);
        }
    }
    if (!drop.empty()) {
        packs_ckpt->unpin(drop);
        for (const auto & id : drop) {
            ckpt_tier_pins.erase(id);
        }
    }
    for (const auto & id : desired) {
        if (ckpt_tier_pins.insert(id).second) {
            packs_ckpt->pin({ id });
        }
    }
}

// whether a snapshot of this context should be written as groups: the window is set, the store is open, and the
// model's serializer can produce a position window at all. A sliding-window model's PARTIAL_ONLY state is the
// window's own rows, so groups would overlap it and put two cells at one position - that is refused, not written
bool server_prompt_cache::groups_enabled(llama_context * ctx_tgt) const {
    return group_tokens > 0 && packs != nullptr && ctx_tgt != nullptr
        && llama_state_seq_span_supported(ctx_tgt)
        && !llama_state_seq_partial_has_rows(ctx_tgt);
}

// LLAMA_WT_PROF=1: where a grouped write-through's staging time goes, one line per staged call
namespace {
struct wt_prof {
    bool    on = false;
    int64_t t0 = 0, pre = 0, pre_pin = 0, pre_prefix = 0, pre_ext = 0, pre_sel = 0, size = 0, wsize = 0, alloc = 0, wdata = 0, hash = 0, store = 0, part = 0, ckpt = 0, tail = 0;
    int     n_win = 0;

    static bool enabled() {
        static const bool e = [] { const char * v = std::getenv("LLAMA_WT_PROF"); return v != nullptr && std::atoi(v) != 0; }();
        return e;
    }

    struct lap {
        wt_prof & p; int64_t & acc; int64_t t;
        lap(wt_prof & p, int64_t & acc) : p(p), acc(acc), t(p.on ? ggml_time_us() : 0) {}
        ~lap() { if (p.on) { acc += ggml_time_us() - t; } }
    };

    void print(size_t bytes) const {
        if (!on) {
            return;
        }
        SRV_INF(" - L2: wt-prof %.1f MiB in %.1f ms: pre %.1f (pin+ckpt hash %.1f, prefix %.1f, ext %.1f, select %.1f), sizes %.1f, window size %.1f, alloc %.1f, window data %.1f, hash %.1f, "
                "store %.1f, partial+draft %.1f, ckpt %.1f, tail+rest %.1f ms, %d window(s)\n",
                bytes / (1024.0 * 1024.0), (ggml_time_us() - t0) / 1000.0, pre / 1000.0, pre_pin / 1000.0, pre_prefix / 1000.0, pre_ext / 1000.0, pre_sel / 1000.0, size / 1000.0, wsize / 1000.0, alloc / 1000.0,
                wdata / 1000.0, hash / 1000.0, store / 1000.0, part / 1000.0, ckpt / 1000.0, tail / 1000.0, n_win);
    }
};
}

size_t server_prompt_cache::write_through_groups(const server_prompt & prompt, int n_tokens,
        const std::vector<cache_group_id> & groups_in,
        llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id,
        std::vector<cache_group_id> & groups_out, bool tail, int chunk_windows, int n_whole_prev,
        const std::vector<cache_group_id> & draft_in, std::vector<cache_group_id> * draft_out_ptr,
        wt_record * rec, int trigger, int ckpt_tokens, int recorded_ckpt, int * chosen_ckpt, bool split_tail) {
    groups_out.clear();

    wt_prof prof;
    prof.on = wt_prof::enabled();
    prof.t0 = prof.on ? ggml_time_us() : 0;

    // the draft list comes back only to a caller that keeps one; a caller without a draft context, or one
    // walking a list it does not own, still gets a record whose lists agree window for window
    std::vector<cache_group_id> draft_local;
    std::vector<cache_group_id> & draft_out = draft_out_ptr != nullptr ? *draft_out_ptr : draft_local;
    draft_out.clear();

    if (!groups_enabled(ctx_tgt) || n_tokens <= 0 || n_tokens > (int) prompt.tokens.size() || !disk_lora_ok(prompt)) {
        return 0;
    }

    // [stream] a pass of this sequence is on the writer: the next one starts from where it lands
    if (wt_stream_seqs.count(seq_id) != 0) {
        return 0;
    }

    // windows are positions and the record's cut is tokens: the two differ past a media chunk. With media a record
    // is only written at the tip, where both ends are known; the passes before it stage rows only
    const bool media = prompt.tokens.has_media();
    const int  n_pos = media ? (int) prompt.tokens.n_pos_of((size_t) n_tokens) : n_tokens;

    // whole windows only: a record names the groups it holds, so a snapshot covers the positions it can name
    // and the rows between the last boundary and the tip stay in RAM for the next one
    const int n_groups_all = n_pos / group_tokens;

    if (n_groups_all <= 0) {
        return 0;
    }

    // continue from the groups this conversation already has on disk. a list longer than this snapshot means
    // the seat went backwards (an edit, a rollback into the history): the windows past the cut describe rows
    // that are gone, so the record covers fewer windows
    std::vector<cache_group_id> groups = groups_in;

    if (l2_list_windows(groups) > n_groups_all) {
        groups.resize(l2_list_ids_for(groups, n_groups_all));
    }

    // the rows this pass is about to name, held for as long as it is doing so. Everything below asks the store what
    // it holds - how many of the list it is missing, and the exists answer each window takes - and an answer is only
    // worth something while the groups behind it cannot be taken: a punch the writer thread runs between jobs could
    // take them between the answer and the submit, and the record that landed after it would name rows that were
    // gone. The hold is let go on every return that does not hand the ids to a job, and the job's own pin overlaps
    // it around the submit, so an id this pass names is never at zero references from the answer to the landing
    std::vector<cache_group_id> held;

    struct hold_until_returned {
        cache_pack_store *                  store;
        const std::vector<cache_group_id> * ids;

        ~hold_until_returned() {
            if (store != nullptr && !ids->empty()) {
                store->unpin(*ids);
            }
        }
    } hold_guard{packs.get(), &held};

    // the list is only worth its ids while the store holds the rows behind them. The disk tier drops a conversation
    // that aged out (reap_seconds) or that its budget cannot hold, and the punch right after the drop takes the rows
    // - while the seat that is still writing this conversation keeps its cursor, as it must: a load that installed
    // nothing leaves the written point alone. Nothing else notices, so without this check every later record of that
    // conversation names windows which are gone: not a wrong answer, but a conversation the cache can never read
    // back, because the cursor insists those windows are already on disk and re-extracts nothing. Starting the list
    // over costs one walk of the seat's own KV, which is the last copy of these rows there is.
    //
    // Both lists are checked: the draft's rows are named by the same record, and a draft id that is gone leaves the
    // same conversation unable to restore its speculation for the rest of the seat's life
    bool list_restarted = false;

    // [shard] a conversation another box owns: the list names the owner's groups, and what it holds is asked of the
    // owner's store as this box sees it. The owner checks the record against its own store when it lands
    if (!released.empty() && is_released(prompt)) {
        return 0;
    }

    const std::string forward = forward_of(prompt);
    cache_pack_store * fwd_rows = forward.empty() ? nullptr : peer_store(false);
    cache_pack_store * fwd_ckpt = forward.empty() ? nullptr : peer_store(true);

    if (packs && forward.empty()) {
        // one step, both halves: the groups the store has are held as they are counted. Asking first and pinning
        // after would leave a window for a punch to take exactly what the answer said was there
        wt_prof::lap lp(prof, prof.pre_pin);
        const size_t gone = packs->pin_missing(groups, held) + packs->pin_missing(draft_in, held);

        if (gone > 0) {
            SRV_WRN(" - L2: the disk tier no longer holds %zu of the %zu group(s) sequence %d names - the record "
                    "starts over and re-extracts them from the seat\n",
                    gone, groups.size() + draft_in.size(), seq_id);

            groups.clear();
            list_restarted = true;
        }
    }

    // every whole window this snapshot could cover is already named: writing the list again would make a new
    // record naming the same groups for nothing, and the rows between the last boundary and the tip are not a
    // window yet. A release is the exception when no record covers them: its caller would otherwise save the whole
    // state, copying every row the packs hold, only to persist the little a span cannot carry
    const bool needs_record = tail && (rec == nullptr || !rec->written) && n_pos == n_groups_all * group_tokens;

    if (l2_list_windows(groups) == n_groups_all && !(tail && n_pos > n_groups_all * group_tokens) && !needs_record) {
        return 0;
    }

    // the windows still to write split in two: the backlog, whole at the seat's last pass and still unwritten (a
    // state that came back as a whole record has all of it there), and the ones this pass made whole. A cold
    // prefill has no backlog, and capping its windows left the rest for the release to write in one call
    const int n_have   = l2_list_windows(groups);
    const int n_prev   = n_whole_prev < 0 ? n_groups_all : n_whole_prev;
    const int backlog  = std::max(0, std::min(n_prev, n_groups_all) - n_have);
    const int fresh    = std::max(0, n_groups_all - std::max(n_prev, n_have));

    // only the backlog is capped: a pass covers every window it made whole, plus a chunk of the backlog, and the
    // walk continues at the next pass; the record lands at the tip
    bool chunk      = false;
    int    n_groups = n_groups_all;

    if (!tail && chunk_windows > 0 && backlog > chunk_windows) {
        n_groups = n_have + fresh + chunk_windows;
        chunk    = true;
    }

    // the cadence: the rows go to the store every pass and are never rewritten, while a record's non-row state is
    // rewritten whole by every pass. A pass short of --cache-tier-record-tokens stages only its rows (the chunk path:
    // no record, no checkpoint states) and the record that names them comes at the next cadence point
    if (!tail && record_tokens > 0 && rec != nullptr &&
        (int64_t) n_groups * group_tokens - rec->n_recorded < (int64_t) record_tokens) {
        chunk = true;
    }

    // [wear] --cache-tier-chunk-tokens: a chunk is a second copy of rows the record that follows would name anyway, so
    // a conversation too short to be worth two writes, or one the operator never wants chunked, is written once.
    // Turned off here rather than at the caller so the record that replaces it still names every window
    if (chunk && (chunk_tokens == 0 || (chunk_tokens > 0 && n_tokens < chunk_tokens))) {
        chunk   = false;
        n_groups = n_groups_all;
    }

    // a media prompt has no window-aligned record to turn a pass into, whatever --cache-tier-chunk-tokens says
    if (media && !tail) {
        chunk = true;
    }

    // [stage-cap] --cache-tier-wt-stage-mib: a deep conversation's windows are gigabytes, and every byte of them is a copy
    // on the server thread with the batch waiting. A capped pass walks fewer windows and leaves the rest as the next
    // pass's backlog; the record it writes is priced as before, since the checkpoint states dominate it.
    // A tip record over the cap stages its first windows as a chunk, rows only; the record comes with the last piece
    if (wt_stage_cap > 0 && n_groups > n_have) {
        const llama_pos p0 = (llama_pos) n_have * group_tokens;
        size_t per_window = llama_state_seq_get_size_span(ctx_tgt, seq_id, p0, p0 + group_tokens);
        if (ctx_dft != nullptr && l2_record_version(packs_ckpt != nullptr, state_dtype) >= L2_SPILL_VERSION_DRAFT &&
                llama_state_seq_span_supported(ctx_dft) && !llama_state_seq_partial_has_rows(ctx_dft)) {
            per_window += llama_state_seq_get_size_span(ctx_dft, seq_id, p0, p0 + group_tokens);
        }
        if (per_window > 0) {
            const int fit = (int) std::max<size_t>(1, wt_stage_cap / per_window);
            const int n_new = n_groups - n_have;
            if (fit < n_new) {
                if (tail && !split_tail) {
                    SRV_INF(" - L2: a tip record of %d window(s) is over --cache-tier-wt-stage-mib (%.3f MiB) and this "
                            "caller cannot write it in pieces: not now\n", n_new, (double) wt_stage_cap / (1024.0 * 1024.0));
                    return 0;
                }
                n_groups = n_have + fit;
                if (tail) {
                    tail  = false;
                    chunk = true;
                }
                SRV_INF(" - L2: write-through walks %d of %d window(s) this pass%s: --cache-tier-wt-stage-mib caps it at %.3f MiB\n",
                        fit, n_new, chunk ? ", rows only" : "", (double) wt_stage_cap / (1024.0 * 1024.0));
            }
        }
    }

    // a release writes the record for the whole conversation: the rows past the last boundary are too few and too
    // specific to be a window of their own, so they ride in the record. without them the tip would have to be
    // saved as a whole state, which copies back every row the groups already hold
    const int n_snap = tail || media ? n_tokens : n_groups * group_tokens;

    // [recr-depth] a rows-only chunk carries no state and no record, so only a record is held to this: the cut it
    // states is where the recurrent state is
    if (!chunk && state_recurrent && !l2_recurrent_cut_ok(ctx_tgt, seq_id, media ? n_pos : n_snap, n_snap)) {
        return 0;
    }

    if (spill_write_refused(prompt.tokens, n_snap, prompt.retention)) {
        return 0;
    }

    server_prompt prefix;
    std::vector<char> packed;

    int64_t t_pre = prof.on ? ggml_time_us() : 0;
    const auto pre_lap = [&](int64_t & acc) {
        if (prof.on) {
            const int64_t t = ggml_time_us();
            acc += t - t_pre;
            t_pre = t;
        }
    };

    if (!l2_prefix_at(prompt, n_snap, prefix)) {
        return 0;
    }

    try {
        packed = prefix.tokens.serialize();
    } catch (const std::exception & err) {
        SRV_WRN(" - L2: cannot serialize the grouped prompt (%s), skipping\n", err.what());
        return 0;
    }

    // the envelope: v9 when the checkpoint store is open, else a test hook's older layout. Decided before the
    // sizes, because the draft's rows are groups only in a record that can name them
    uint32_t version = l2_record_version(packs_ckpt != nullptr, state_dtype);

    pre_lap(prof.pre_prefix);

    const l2_ckpt_hash_scope ckpt_hashes(prefix);

    pre_lap(prof.pre_pin);   // the checkpoint states' hashes; the store pins before this are a few microseconds

    // the state a span does not carry: the recurrent half of a hybrid's sequence state, and 8 bytes of framing
    // for a pure attention model. the rows themselves are the groups. The draft context's rows are groups too when
    // its serializer can produce a window; otherwise its whole state rides in the record, as before v9
    const size_t bytes_part =           llama_state_seq_get_size_ext(ctx_tgt, seq_id, state_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    const bool    draft_rows = ctx_dft != nullptr && version >= L2_SPILL_VERSION_DRAFT
        && llama_state_seq_span_supported(ctx_dft) && !llama_state_seq_partial_has_rows(ctx_dft);
    const size_t bytes_drft = ctx_dft
        ? llama_state_seq_get_size_ext(ctx_dft, seq_id, state_flags(draft_rows ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE))
        : 0;

    pre_lap(prof.pre_ext);

    // [wear] the seat's cursor only moves with write-through, so a release with it off counted from 0 and the gate
    // never closed. The store knows what this conversation has; inside the interval its states are named
    const bool ckpt_gate = ckpt_tokens > 0 && packs_ckpt != nullptr;
    const int  ckpt_from = ckpt_gate ? std::max(recorded_ckpt, stored_ckpt_depth(prefix)) : recorded_ckpt;
    cache_pack_store * ckpt_store = forward.empty() ? packs_ckpt.get() : (packs_ckpt ? fwd_ckpt : nullptr);
    l2_tip_resume_skip = !tail;
    auto ckpt_bytes = l2_select_ckpt_state(prefix, spill_ckpt_bytes, spill_ckpt_max, ckpt_store,
                                                  ckpt_tokens, ckpt_from, chosen_ckpt, carry_ckpt_trail, ckpt_band_tokens,
                                                  ckpt_interval_names);
    l2_tip_resume_skip = false;

    pre_lap(prof.pre_sel);

    // sizes before allocations, as in the whole-state path: the windows are walked twice, and the second walk
    // is the one that copies rows
    size_t bytes_span = 0;

    // one walk of each context's cells for all of them, kept for the copy below
    const int g_first = n_have;
    const int n_wnew  = std::max(0, n_groups - g_first);

    // [rows] a window whose positions hold more rows than it has positions is written as runs of at most that many
    // rows, the target's and the draft's cut alike so the two lists stay id for id. Text holds one row per position,
    // so only media can. Only a record that can say so (v12, over the v9 layout) is cut
    const uint32_t rows_cap = media && version >= L2_SPILL_VERSION_DRAFT ? l2_rows_cap(group_tokens) : 0;

    std::vector<llama_state_span_rows> runs;

    std::vector<size_t> sz_tgt;
    std::vector<size_t> sz_dft;

    if (prof.on) {
        prof.pre = ggml_time_us() - prof.t0;
    }

    if (n_wnew > 0) {
        wt_prof::lap lp(prof, prof.size);
        const llama_pos p_first = (llama_pos) g_first * group_tokens;

        std::vector<uint32_t> rows(n_wnew, 0);

        if (rows_cap > 0) {
            std::vector<uint32_t> rows_dft(n_wnew, 0);

            if (!llama_state_seq_get_span_n_rows(ctx_tgt, seq_id, p_first, group_tokens, (uint32_t) n_wnew, rows.data()) ||
                    (draft_rows && !llama_state_seq_get_span_n_rows(ctx_dft, seq_id, p_first, group_tokens, (uint32_t) n_wnew, rows_dft.data()))) {
                return 0;
            }

            for (int w = 0; w < n_wnew; ++w) {
                rows[w] = std::max(rows[w], rows_dft[w]);
            }
        }

        l2_window_runs(group_tokens, g_first, rows, rows_cap, runs);

        sz_tgt.assign(runs.size(), 0);
        sz_dft.assign(runs.size(), 0);

        if (!llama_state_seq_get_spans_rows(ctx_tgt, seq_id, runs.data(), (uint32_t) runs.size(), sz_tgt.data(), nullptr) ||
                (draft_rows && !llama_state_seq_get_spans_rows(ctx_dft, seq_id, runs.data(), (uint32_t) runs.size(), sz_dft.data(), nullptr))) {
            return 0;
        }

        for (size_t u = 0; u < runs.size(); ++u) {
            bytes_span += sz_tgt[u] + sz_dft[u];
        }
    }

    const int n_runs = (int) runs.size();

    // price the boundary, once, from the bytes this snapshot is about to write. The rows of these windows are
    // written once and never again (the seat's cursor is the group list), while the record - the state a span
    // cannot carry, the draft state and the checkpoint states - is rewritten at every boundary
    if (wt_auto) {
        const size_t n_new      = (size_t) (n_groups - n_have);
        const size_t bytes_record = bytes_part + bytes_drft + l2_sum(ckpt_bytes);

        if (n_new > 0 && bytes_span > 0 && bytes_record > 0) {
            const uint64_t per_window = bytes_span / n_new;
            const uint64_t want       = (uint64_t) WT_AUTO_RATIO * bytes_record * (uint64_t) group_tokens / per_window;

            uint64_t aligned = ((want + (uint64_t) group_tokens - 1) / (uint64_t) group_tokens) * (uint64_t) group_tokens;

            aligned = std::min<uint64_t>(std::max<uint64_t>(aligned, (uint64_t) group_tokens), 1u << 20);

            wt_tokens = (int32_t) aligned;
            wt_auto   = false;

            SRV_INF(" - L2: write-through boundary set to %d tokens: a snapshot writes %.3f MiB of rows and "
                    "rewrites %.3f MiB of state a span cannot carry (%zu window(s) of %d tokens, %.1f KiB each)\n",
                    wt_tokens,
                    (double) wt_tokens * per_window / (double) group_tokens / (1024.0 * 1024.0),
                    bytes_record / (1024.0 * 1024.0), n_new, group_tokens,
                    per_window / 1024.0);
        }
    }

    // the rows past the last whole window, for a record that covers the conversation's tip. they are read like
    // any other span and installed like one, but they live in this file because no group names them
    const llama_pos p_tail0 = (llama_pos) n_groups_all * group_tokens;
    const size_t    bytes_tail = (tail && n_pos > n_groups_all * group_tokens)
        ? llama_state_seq_get_size_span(ctx_tgt, seq_id, p_tail0, (llama_pos) n_pos)
        : 0;

    // the draft's own rows past its last whole window: the draft has to reach as far as the target or every
    // speculative batch fails its position check, so a tip record carries them in a section of their own
    const size_t bytes_drft_tail = (draft_rows && tail && n_pos > n_groups_all * group_tokens)
        ? llama_state_seq_get_size_span(ctx_dft, seq_id, p_tail0, (llama_pos) n_pos)
        : 0;

    // a pinned layout below v7 has its shape decide its version, because a v6 reader expects a tail block and a
    // v5 reader stops before one
    if (version < L2_SPILL_VERSION_SECTIONS) {
        version = bytes_tail > 0 ? L2_SPILL_VERSION_TAIL : L2_SPILL_VERSION_GROUPS;
    }

    // a chunk stages nothing but its rows: no record, no checkpoint states, no tail
    const size_t bytes_all = chunk
        ? bytes_span
        : bytes_part + bytes_drft + l2_sum(ckpt_bytes) + bytes_span + bytes_tail + bytes_drft_tail;

    // [shutdown-flush] the disk tier has no room for a record this size: say so, the flush reports it
    if (shutdown_flush && limit_disk > 0 && bytes_all > limit_disk) {
        SRV_WRN(" - L2: [shutdown] %d tokens (%.3f MiB) does not fit the disk tier limit (%.3f MiB): not written\n",
                n_tokens, bytes_all / (1024.0 * 1024.0), limit_disk / (1024.0 * 1024.0));
        groups_out.clear();
        draft_out.clear();
        return 0;
    }

    // [spill-cost] the write gates: a chunk carries rows a later record would name, so it answers to the same
    // three gates its record does - a conversation nothing is written for writes no rows either
    if (!spill_write_ok(prompt.tokens, n_snap, n_tokens, bytes_all, prompt.retention)) {
        groups_out.clear();
        draft_out.clear();
        return 0;
    }

    if (wt_staged_bytes > 0 && wt_permit_bytes > 0 && wt_staged_bytes + bytes_all > wt_permit_bytes) {
        SRV_INF(" - L2: grouped write-through skipped for %d tokens (%.3f MiB), permit full (%.3f / %.3f MiB staged)\n",
                n_snap, bytes_all / (1024.0 * 1024.0), wt_staged_bytes / (1024.0 * 1024.0), wt_permit_bytes / (1024.0 * 1024.0));
        return 0;
    }

    // the runs are copied a slab at a time: one walk of the cells and one locked buffer per slab, which the
    // staged groups share until the writer is done with them
    static constexpr size_t WT_SLAB_BYTES = 256ull * 1024 * 1024;

    struct wt_slab {
        int              u0 = 0;
        int              u1 = 0;
        size_t           bytes = 0;
        common_state_buf buf;
    };
    std::vector<wt_slab> slabs;
    for (int u0 = 0; u0 < n_runs;) {
        wt_slab sl;
        sl.u0 = u0;
        sl.u1 = u0;
        while (sl.u1 < n_runs && (sl.u1 == u0 || sl.bytes + sz_tgt[sl.u1] + sz_dft[sl.u1] <= WT_SLAB_BYTES)) {
            sl.bytes += sz_tgt[sl.u1] + sz_dft[sl.u1];
            sl.u1++;
        }
        u0 = sl.u1;
        slabs.push_back(std::move(sl));
    }

    // everything this pass stages, placed before anything is named or copied. A strict arena that cannot place it
    // is the state the stream below exists for: the arena full of checkpoint states that only a landed record lets
    // go, so a write that waits for room would wait forever
    common_state_buf st_main, st_drft, st_drft_tail, st_tail;
    bool             stream = false;
    // test hook: every write that could be streamed is, so a test can compare its files with the staged ones
    static const bool stream_always = [] {
        const char * e = std::getenv("LLAMA_SERVER_L2_WT_STREAM");
        return e != nullptr && std::atoi(e) != 0;
    }();
    try {
        wt_prof::lap lp(prof, prof.alloc);
        if (stream_always && forward.empty()) {
            throw common_state_buf_full(bytes_all);
        }
        for (auto & sl : slabs) {
            sl.buf.resize(sl.bytes, /*pin=*/ true);
        }
        if (!chunk) {
            st_main.resize(bytes_part);
            st_drft.resize(bytes_drft);
            st_drft_tail.resize(bytes_drft_tail);
            st_tail.resize(bytes_tail);
        }
    } catch (const std::exception & err) {
        slabs.clear();
        st_main = st_drft = st_drft_tail = st_tail = common_state_buf();

        const bool full = dynamic_cast<const common_state_buf_full *>(&err) != nullptr;
        // [stream] the pass goes to the writer as a plan of where its bytes lie, read there and written as it is read.
        // Only for a sequence nothing decodes into: the epoch catches what still changes it under the read
        const char * not_streamed = !full ? "" : !(packs && packs_ckpt && version >= L2_SPILL_VERSION_SECTIONS) ?
                                    ", not streamed: no row and checkpoint stores" : !wt_stream_ok || !seq_idle ?
                                    ", not streamed" : !seq_idle(seq_id) ? ", not streamed: the sequence is busy" : nullptr;
        if (not_streamed != nullptr) {
            SRV_WRN(" - L2: cannot stage %.3f MiB for grouped write-through (%s)%s, skipping\n", bytes_all / (1024.0 * 1024.0),
                    err.what(), not_streamed);
            groups_out.clear();
            draft_out.clear();
            return 0;
        }
        stream = true;
    }

    auto job = std::make_shared<l2_write_job>();
    job->through = true;
    job->batch   = prompt.batch;
    // a chunk is rows and nothing else, so it is its own trigger whatever the caller is doing
    job->trigger = chunk ? L2_WEAR_CHUNK : trigger;
    job->forward = forward;
    if (!forward.empty()) {
        job->seq = seq_id;
    }
    if (!chunk) {
        job->release       = next_release;
        job->tip_adoptable = !next_release.owner.empty() || next_tip_adoptable;
    }

    if (!chunk) {
        job->path   = (forward.empty() ? record_dir() : forward) + "/" + l2_spill_name(model_key, n_snap, packed);
        job->version = version;

        // a state the owner holds is named, not sent; one it lacks goes with the record
        wt_prof::lap lp(prof, prof.ckpt);
        job->n_ckpt_states = l2_stage_ckpt_state(prefix, ckpt_bytes,
                                                  version >= L2_SPILL_VERSION_NAMED ? (forward.empty() ? packs_ckpt.get() : fwd_ckpt) : nullptr, *job);
        if (forward.empty() && version >= L2_SPILL_VERSION_NAMED) {
            keep_prefix_ckpts(prefix, ckpt_bytes, *job);
        }
        if (!l2_ckpt_copy_ok(job->ckpt.size())) {
            SRV_INF(" - L2: grouped write-through skipped for %d tokens: the writer holds its inline checkpoint copies\n", n_snap);
            groups_out.clear();
            draft_out.clear();
            return 0;
        }
    } else {
        job->groups_only = true;
        job->seq         = seq_id;
    }

    groups_out = groups;
    // one written point: when the target's list was dropped, the record that named the draft's windows for it went
    // too, so the draft's rows come out of its context again beside the target's
    draft_out  = list_restarted ? std::vector<cache_group_id>() : draft_in;
    // window for window with the target's list: draft ids past it name rows of a cut, or another conversation
    if (draft_out.size() > groups_out.size()) {
        draft_out.resize(groups_out.size());
    }

    // one window's worth of rows out of one context, named by the window and the bytes: the id is pushed to
    // `list`, and the payload staged unless the store already holds it. A window holding no rows is named by an
    // id with no hash so the cursor still advances and the record says "nothing here" rather than "not covered
    // yet" - the difference is what tells a restore to skip it instead of retry it
    const auto name_window = [&](llama_pos p0, const common_state_buf & slab, size_t off, size_t sz,
                                 const std::pair<uint64_t, uint64_t> & h, std::vector<cache_group_id> & list) {
        cache_group_id id;
        id.key.pos_lo   = p0;
        id.key.n_window = group_tokens;

        prof.n_win++;

        if (sz == 0) {
            list.push_back(id);
            return;
        }

        id.hash_hi = h.first;
        id.hash_lo = h.second;

        list.push_back(id);

        wt_prof::lap lp_store(prof, prof.store);

        // the answer and the claim are one step: the group is held from the moment the store says it has it, so a
        // punch on the writer's thread cannot take it between the question and the submit. A held group is not
        // written again - the store has it - and the hold is let go when this pass is done with it
        if (!forward.empty()) {
            if (!fwd_has(fwd_rows, id)) {
                job->new_groups.emplace_back(id, l2_bytes(slab, off, sz));
            }
        } else if (!packs->exists_and_pin(id)) {
            job->new_groups.emplace_back(id, l2_bytes(slab, off, sz));
        } else {
            held.push_back(id);
        }
    };

    // [stream] where each run's bytes lie, captured here; the writer names them, writes the ones the store lacks and
    // the record from these places, while this thread decodes
    if (stream) {
        job->plan.reset(llama_state_plan_init());
        job->s_runs.resize(n_runs);
        bool ok = true;
        for (int u = 0; ok && u < n_runs; ++u) {
            auto & r = job->s_runs[u];
            r.run    = runs[u];
            r.sz_tgt = sz_tgt[u];
            r.sz_dft = draft_rows ? sz_dft[u] : 0;
            if (r.sz_tgt > 0) {
                r.sec_tgt = llama_state_plan_add_span_rows(job->plan.get(), ctx_tgt, seq_id, &runs[u]);
                ok = r.sec_tgt >= 0 && llama_state_plan_size(job->plan.get(), r.sec_tgt) == r.sz_tgt;
            }
            if (ok && r.sz_dft > 0) {
                r.sec_dft = llama_state_plan_add_span_rows(job->plan.get(), ctx_dft, seq_id, &runs[u]);
                ok = r.sec_dft >= 0 && llama_state_plan_size(job->plan.get(), r.sec_dft) == r.sz_dft;
            }
        }
        if (!ok) {
            SRV_WRN(" - L2: the rows of sequence %d could not be planned whole, skipping the snapshot\n", seq_id);
            groups_out.clear();
            draft_out.clear();
            return 0;
        }
        job->s_ctx_tgt    = ctx_tgt;
        job->s_ctx_dft    = draft_rows || bytes_drft > 0 ? ctx_dft : nullptr;
        job->s_seq        = seq_id;
        job->s_fwd_rows   = fwd_rows;
        job->s_window     = group_tokens;
        job->s_draft_rows = draft_rows;
        job->s_tokens     = prefix.tokens.clone();
        job->s_n_snap     = n_snap;
        job->s_ckpt_depth = chosen_ckpt != nullptr ? *chosen_ckpt : 0;
        job->streamed     = true;
    }

    for (auto & sl : slabs) {
        const int u0 = sl.u0;
        const int u1 = sl.u1;
        const size_t slab_bytes = sl.bytes;

        const int n_run = u1 - u0;

        // the slab goes with this pass unless a staged group shares it
        common_state_buf slab = std::move(sl.buf);

        // target runs first, then the draft's, back to back in the slab
        std::vector<size_t>    off_tgt(n_run), off_dft(n_run);
        std::vector<uint8_t *> dst_tgt(n_run), dst_dft(n_run);
        {
            uint8_t * base = slab.data();
            size_t    at   = 0;
            for (int u = 0; u < n_run; ++u) {
                off_tgt[u] = at;
                dst_tgt[u] = base + at;
                at += sz_tgt[u0 + u];
            }
            for (int u = 0; u < n_run; ++u) {
                off_dft[u] = at;
                dst_dft[u] = base + at;
                at += sz_dft[u0 + u];
            }
        }

        bool ok;
        {
            wt_prof::lap lp(prof, prof.wdata);
            ok = llama_state_seq_get_spans_rows(ctx_tgt, seq_id, runs.data() + u0, (uint32_t) n_run, sz_tgt.data() + u0, dst_tgt.data());
            if (ok && draft_rows) {
                ok = llama_state_seq_get_spans_rows(ctx_dft, seq_id, runs.data() + u0, (uint32_t) n_run, sz_dft.data() + u0, dst_dft.data());
            }
        }

        if (!ok) {
            // the rows moved under the read - a sequence that shrank mid-snapshot. the snapshot did not land,
            // which is what the caller was told to expect from any 0 return
            SRV_WRN(" - L2: row groups [%d, %d) of sequence %d could not be read whole, skipping the snapshot\n",
                    runs[u0].p0, runs[u1 - 1].p1, seq_id);
            groups_out.clear();
            draft_out.clear();
            return 0;
        }

        // the runs' hashes on a few threads: each is a read of its own range of the slab
        std::vector<std::pair<uint64_t, uint64_t>> h_run(2 * (size_t) n_run, { 0, 0 });
        {
            wt_prof::lap lp(prof, prof.hash);
            const common_state_buf & cs = slab;
            const auto hash_one = [&](size_t j) {
                const int    u   = (int) (j % (size_t) n_run);
                const bool   dft = j >= (size_t) n_run;
                const size_t sz  = dft ? sz_dft[u0 + u] : sz_tgt[u0 + u];
                if (sz > 0) {
                    cache_pack_store::hash128(cs.data() + (dft ? off_dft[u] : off_tgt[u]), sz, h_run[j].first, h_run[j].second);
                }
            };
            const size_t n_jobs    = 2 * (size_t) n_run;
            const size_t n_threads = std::min<size_t>(8, std::max<size_t>(1, slab_bytes / (16u << 20)));
            if (n_threads <= 1) {
                for (size_t j = 0; j < n_jobs; ++j) {
                    hash_one(j);
                }
            } else {
                std::atomic<size_t>      next{0};
                std::vector<std::thread> workers;
                workers.reserve(n_threads);
                for (size_t t = 0; t < n_threads; ++t) {
                    workers.emplace_back([&]() {
                        for (size_t j = next++; j < n_jobs; j = next++) {
                            hash_one(j);
                        }
                    });
                }
                for (auto & th : workers) {
                    th.join();
                }
            }
        }

        // run for run, the target's then the draft's, as the two lists name them
        for (int u = 0; u < n_run; ++u) {
            const llama_pos p0 = runs[u0 + u].p0;

            name_window(p0, slab, off_tgt[u], sz_tgt[u0 + u], h_run[u], groups_out);

            // the draft's rows for the same run, so a record's two lists stay id for id. A draft serializer that
            // cannot produce a window leaves the list empty and the record carries the whole draft state instead
            if (draft_rows) {
                name_window(p0, slab, off_dft[u], sz_dft[u0 + u], h_run[n_run + u], draft_out);
            }
        }

    }
    slabs.clear();

    // [rows] a list with a window in several ids is a layout only a v12 reader takes id by id
    if (!chunk && l2_list_split(groups_out)) {
        version      = std::max(version, L2_SPILL_VERSION_ROWS);
        job->version = version;
    }

    if (chunk && stream) {
        // the rows go out on the writer; the seat's list moves when they land (take_wt_stream_landed)
        job->groups       = groups_out;
        job->draft_groups = draft_rows ? draft_out : std::vector<cache_group_id>();
        job->bytes        = 0;
        job->s_epoch_tgt  = llama_state_seq_epoch(ctx_tgt, seq_id);
        job->s_epoch_dft  = job->s_ctx_dft != nullptr ? llama_state_seq_epoch(job->s_ctx_dft, seq_id) : 0;
        job->t_start      = ggml_time_us();

        wt_stream_seqs.insert(seq_id);
        l2_enqueue(std::move(job));
        groups_out.clear();
        draft_out.clear();
        return 0;
    }

    if (chunk) {
        // a chunk is rows and nothing else: no file, no header, no entry - the record naming them lands at the tip.
        // the permit was charged bytes_span, and bytes_groups is what gives it back
        job->groups       = groups_out;
        job->draft_groups = draft_rows ? draft_out : std::vector<cache_group_id>();
        job->bytes        = 0;
        job->bytes_groups = bytes_span;
        job->t_start      = ggml_time_us();

        wt_staged_bytes += bytes_all;
        l2_enqueue(std::move(job));

        prof.print(bytes_all);

        return bytes_all;
    }

    job->draft_groups = draft_rows ? draft_out : std::vector<cache_group_id>();

    {
        server_prompt_cache_state hdr_state;
        hdr_state.prompt = prefix.clone();

        // at v7 the tail is a section like any other, so the version says how the payload is laid out and the
        // manifest says what is in it. Below v7 the shape decided the version, because a v6 reader expects a tail
        // block and a v5 reader stops before one
        job->header  = l2_make_header(version, hdr_state, packed, ckpt_bytes, &groups_out, &job->ckpt_named,
                                      draft_rows ? &job->draft_groups : nullptr);
    }

    // what the entry can still say about its resume points once a shed takes their bytes out of RAM
    job->ckpt_meta  = l2_ckpt_meta_of(prefix);
    job->ckpt_sizes = ckpt_bytes;

    const int64_t t_tail0 = prof.on ? ggml_time_us() : 0;

    if (stream) {
        // [stream] the record's own sections are planned here too; the writer builds the header once the rows are named
        const auto add = [&](int32_t sec, size_t n) {
            return n == 0 ? true : sec >= 0 && llama_state_plan_size(job->plan.get(), sec) == n;
        };
        llama_state_plan * plan = job->plan.get();
        job->s_sec_main = bytes_part > 0 ? llama_state_plan_add_data(plan, ctx_tgt, seq_id, state_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) : -1;
        job->s_sec_drft = bytes_drft > 0 ? llama_state_plan_add_data(plan, ctx_dft, seq_id,
                state_flags(draft_rows ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE)) : -1;
        job->s_sec_tail = bytes_tail > 0 ? llama_state_plan_add_data_span(plan, ctx_tgt, seq_id, p_tail0, (llama_pos) n_pos) : -1;
        job->s_sec_drft_tail = bytes_drft_tail > 0 ? llama_state_plan_add_data_span(plan, ctx_dft, seq_id, p_tail0, (llama_pos) n_pos) : -1;
        if (!add(job->s_sec_main, bytes_part) || !add(job->s_sec_drft, bytes_drft) || !add(job->s_sec_tail, bytes_tail) ||
                !add(job->s_sec_drft_tail, bytes_drft_tail)) {
            SRV_WRN(" - L2: the state of sequence %d could not be planned whole, skipping the snapshot\n", seq_id);
            groups_out.clear();
            draft_out.clear();
            return 0;
        }
        job->s_main          = bytes_part;
        job->s_drft          = bytes_drft;
        job->s_tail          = bytes_tail;
        job->s_drft_tail     = bytes_drft_tail;
        job->has_tail        = bytes_tail > 0;
        job->bytes_drft_tail = bytes_drft_tail;
        job->s_hdr.prompt    = prefix.clone();
        job->s_packed        = packed;
        job->s_epoch_tgt     = llama_state_seq_epoch(ctx_tgt, seq_id);
        job->s_epoch_dft     = job->s_ctx_dft != nullptr ? llama_state_seq_epoch(job->s_ctx_dft, seq_id) : 0;
    } else {

    job->main      = std::move(st_main);
    job->drft      = std::move(st_drft);
    job->drft_tail = std::move(st_drft_tail);

    {
        wt_prof::lap lp(prof, prof.part);
        llama_state_seq_get_data_ext(ctx_tgt, job->main.data(), bytes_part, seq_id, state_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        if (bytes_drft > 0) {
            llama_state_seq_get_data_ext(ctx_dft, job->drft.data(), bytes_drft, seq_id,
                                         state_flags(draft_rows ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE));
        }
    }

    if (bytes_drft_tail > 0) {
        const size_t got = llama_state_seq_get_data_span(ctx_dft,
                reinterpret_cast<uint8_t *>(job->drft_tail.data()), bytes_drft_tail, seq_id, p_tail0, (llama_pos) n_pos);

        if (got != bytes_drft_tail) {
            SRV_WRN(" - L2: the draft's tail rows [%d, %d) read %zu of %zu bytes, skipping the snapshot\n",
                    p_tail0, n_pos, got, bytes_drft_tail);
            job->drft_tail = common_state_buf();
            groups_out.clear();
            return 0;
        }

        job->bytes_drft_tail = bytes_drft_tail;
    }

    if (bytes_tail > 0) {
        job->tail = std::move(st_tail);

        const size_t got = llama_state_seq_get_data_span(ctx_tgt,
                reinterpret_cast<uint8_t *>(job->tail.data()), bytes_tail, seq_id, p_tail0, (llama_pos) n_pos);

        if (got != bytes_tail) {
            SRV_WRN(" - L2: the tail rows [%d, %d) read %zu of %zu bytes, skipping the snapshot\n",
                    p_tail0, n_pos, got, bytes_tail);
            job->tail = common_state_buf();
            groups_out.clear();
            return 0;
        }

        job->has_tail = true;
    }

    }

    job->groups = groups_out;

    server_prompt_cache_state state;
    state.prompt      = std::move(prefix);
    state.resident    = false;
    state.writing     = true;
    state.uid         = uid_next++;
    state.t_last_used = ggml_time_us();
    state.sessions    = state.prompt.sessions;
    entry_sessions_trim(state, false);

    // the rows are in the packs and the checkpoint states in the file or the store it names, so the entry is an
    // index of them: metadata for the resume points it offers, no copy of their bytes (see write_through)
    l2_set_spilled_ckpts(state, job->ckpt_meta, job->ckpt_sizes, job->ckpt_named);
    state.prompt.checkpoints.clear();
    state.tip_adoptable = job->tip_adoptable;

    states.push_back(std::move(state));
    sessions_trim_global();

    entry_hold(states.back());   // the entry lives for as long as the write of its record does
    job->holds_entry = true;
    job->uid      = states.back().uid;
    job->bytes    = bytes_part + bytes_drft + bytes_tail + bytes_drft_tail; // the record itself; the rows it names go to the packs
    job->bytes_groups = bytes_span;          // staged against the permit, given back with the job
    job->n_tokens = n_snap;
    job->t_start  = ggml_time_us();

    if (rec != nullptr && !stream) {
        // the newest record this conversation has is the one being written now
        rec->n_recorded = n_snap;
        rec->written    = true;
    }

    // charged what was staged: a checkpoint state the store already holds copied nothing
    const size_t bytes_staged = bytes_part + bytes_drft + bytes_drft_tail + job->ckpt.size() + job->bytes_ckpt + bytes_span + bytes_tail;

    if (stream) {
        // [stream] nothing staged and nothing charged: the seat's list and record move when it lands
        job->bytes_groups = 0;
        wt_stream_seqs.insert(seq_id);
        l2_enqueue(std::move(job));
        groups_out.clear();
        draft_out.clear();
        return 0;
    } else {
        wt_staged_bytes += bytes_staged;
        l2_enqueue(std::move(job));
    }

    make_room(0);

    if (prof.on) {
        prof.tail = ggml_time_us() - t_tail0;
    }
    prof.print(bytes_staged);

    return bytes_staged;
}

int server_prompt_cache::wt_chunk_windows(llama_context * ctx_tgt, llama_seq_id seq_id) const {
    static constexpr size_t WT_CHUNK_BYTES = 32ull * 1024 * 1024; // one writer submission's worth of rows

    // read once: the pin is a test hook, and this runs on every write-through pass
    static const int pin = [] {
        const char * e = std::getenv("LLAMA_SERVER_L2_WT_CHUNK_WINDOWS");

        return e != nullptr ? std::max(1, std::atoi(e)) : 0;
    }();

    if (pin > 0) {
        return pin;
    }

    if (ctx_tgt == nullptr || group_tokens <= 0) {
        return 1;
    }

    const size_t per_window = llama_state_seq_get_size_span(ctx_tgt, seq_id, 0, (llama_pos) group_tokens);

    return per_window > 0 ? (int) std::max<size_t>(1, WT_CHUNK_BYTES / per_window) : 1;
}

// the seat is being saved and its rows are already in a file: the entry takes the prompt's
// metadata and stays disk-only, so the eviction copies nothing. only the length the seat itself submitted
// is trusted - a file written for a different number of tokens is a different state, whatever its tokens say
bool server_prompt_cache::adopt_disk_copy(const server_prompt & prompt, int n_written) {
    if (n_written <= 0 || n_written != (int) prompt.tokens.size()) {
        return false;
    }

    // named by uid, not by iterator: settling the write below can drop the entry, and the queue holds writes
    // for other entries too
    uint64_t uid = 0;
    for (const auto & state : states) {
        if (state.dropped || state.resident || state.broken || state.uid == 0) {
            continue; // a resident entry is the normal save's business, not this one's, one on its way out is
                      // not here to be adopted, and a broken record names groups the store has dropped
        }
        // a media record is cut only at its tip, from the seat that held these rows
        const bool state_media = state.view_indexed() ? state.view_media : state.prompt.tokens.has_media();
        if (!state.groups.empty() && !record_at_tip && !state.tip_adoptable && !state_media) {
            // a grouped record names its rows in the pack store, and a seat adopting it would inherit a group list
            // it did not compute, so a snapshot continuing from it could name another conversation's rows - the
            // eviction writes the whole state instead. The restore side reads these records fine
            //
            // [wear] with --cache-tier-record-at-tip the reply-end record already covers this prompt to its tip (the
            // length check above is the whole prompt, and the tail section carries the rows past the last window),
            // so the release has nothing left to write: the entry's group list is the one the tier computed for the
            // very prompt being saved here
            continue;
        }
        if (state.n_tokens_indexed() != (int) prompt.tokens.size() ||
            !are_lora_equal(state.prompt.lora, prompt.lora) ||
            entry_lcp(state, prompt.tokens) != (int) prompt.tokens.size()) {
            continue;
        }
        uid = state.uid;
        break;
    }

    if (uid == 0) {
        return false;
    }

    for (;;) {
        auto it = states.begin();
        for (; it != states.end(); ++it) {
            if (it->uid == uid) {
                break;
            }
        }
        if (it == states.end()) {
            return false; // its write failed and the entry went with it: the caller saves as usual
        }

        if (it->writing) {
            // the seat's own snapshot is still on its way out. this is the point where waiting for it is
            // cheap and the alternative is copying the same rows out of the pool again; the spill path
            // waits here for the same reason. The poll that settles it can drop the entry - a newer record
            // releasing it, or its own failed write-through - and then there is nothing left to adopt
            if (!wait_write(*it)) {
                return false; // the caller saves as usual
            }
            continue;
        }

        if (!it->spilled() || it->spill_bytes == 0) {
            return false;
        }

        // the entry names a file that is not there any more: nothing of this conversation is on the disk, so it
        // cannot be adopted as this prompt's record. The caller writes it out again (a shutdown flush that finds
        // the record gone is the last chance this conversation has of reaching the tier)
        {
            std::error_code ec_gone;
            if (it->spill_path.empty() || !std::filesystem::exists(it->spill_path, ec_gone)) {
                return false;
            }
        }

        // the seat's checkpoints are not copied in: the file carries the depths it was written with, and the entry
        // names those. A depth the file does not carry is not a resume point of it, so a copy here is RAM the tier
        // would count and no rung could ever take back - the ladder's own shed only gives back what a record holds
        it->prompt.pinned_n_tokens     = prompt.pinned_n_tokens;
        it->prompt.turn_start_n_tokens = prompt.turn_start_n_tokens;
        it->prompt.deep_reuse          = prompt.deep_reuse;
        it->prompt.delta               = l2_lazy_link(prompt.delta, &prompt.tokens);
        it->t_last_used                = ggml_time_us();

        SRV_INF(" - L2: adopted the write-through file of %d tokens (%.3f MiB), nothing to spill\n",
                (int) prompt.tokens.size(), it->spill_bytes / (1024.0 * 1024.0));

        return true;
    }
}

// what the records on disk already hold of this conversation, longest first: a release that finds one writes only
// what is past it, and nothing at all when it reaches the prompt's tip. Only a record a restore can read counts -
// one whose file is there, whose rows the store still holds, and which was written for this same conversation
bool server_prompt_cache::ckpt_carried(const server_prompt & prompt, int64_t n_tokens) const {
    for (const auto & state : states) {
        if (state.dropped || state.resident || state.writing || state.broken || state.from_peer || state.salvaged ||
                !state.spilled() || state.spill_bytes == 0 || (int64_t) state.n_tokens_indexed() < n_tokens ||
                state.n_tokens_indexed() > (int) prompt.tokens.size() || !are_lora_equal(state.prompt.lora, prompt.lora)) {
            continue;
        }
        if (l2_ckpt_is_carried(state, n_tokens) &&
                entry_lcp(state, prompt.tokens) == state.n_tokens_indexed()) {
            return true;
        }
    }
    return false;
}

bool server_prompt_cache::record_holds(const server_prompt & prompt, bool count_writing) const {
    const size_t n = prompt.tokens.size();

    for (const auto & state : states) {
        // [rewrite-loop] a write of these same tokens on its way counts too when the caller only asks whether to write
        // them again: the re-seat save loop wrote one 170494-token record five times in 3 s while the first landed
        if (count_writing && state.writing && !state.dropped && !state.broken && !state.from_peer &&
                state.n_tokens_indexed() == (int) n && n > 0 && are_lora_equal(state.prompt.lora, prompt.lora) &&
                entry_lcp(state, prompt.tokens) == (int) n) {
            return true;
        }
        // the same records covered_by() counts
        if (state.dropped || state.resident || state.writing || state.broken || state.from_peer || state.salvaged ||
                !state.spilled() || state.spill_bytes == 0 || state.n_tokens_indexed() != (int) n || n == 0) {
            continue;
        }
        if (!are_lora_equal(state.prompt.lora, prompt.lora) || entry_lcp(state, prompt.tokens) != (int) n) {
            continue;
        }
        const bool all = std::all_of(prompt.checkpoints.begin(), prompt.checkpoints.end(), [&](const auto & c) {
            return l2_ckpt_is_carried(state, c->n_tokens);
        });
        if (all) {
            return true;
        }
    }

    return false;
}

server_prompt_cache::l2_cover server_prompt_cache::covered_by(const server_prompt & prompt,
        const server_prompt_cache_state * exclude) const {
    l2_cover best;

    const int n = (int) prompt.tokens.size();

    if (n == 0) {
        return best;
    }

    for (const auto & state : states) {
        // a resident entry has no file to be covered by, one still being written has none yet, and a peer's rows
        // are the peer's to name - the same entries adopt_disk_copy passes by
        if (&state == exclude || state.dropped || state.resident || state.writing || state.broken ||
            state.from_peer || state.salvaged || !state.spilled() || state.spill_bytes == 0) {
            continue;
        }

        if (!are_lora_equal(state.prompt.lora, prompt.lora)) {
            continue;
        }

        // the shared prefix is what the record holds of this conversation, not the record's own length: a record
        // written at a reply's end carries the reply, and the next prompt re-tokenizes that text a few tokens
        // differently across the boundary. Below the shared prefix the rows are the same either way
        const int lcp = entry_lcp(state, prompt.tokens);

        if (lcp == 0 || lcp <= best.covered) {
            continue;
        }

        best.covered = lcp;

        // the record's list is only worth continuing from as far as the shared prefix goes: past it, the windows
        // name the record's own continuation and not this prompt's. A state that came back from a whole-state
        // record names no window at all, and then the walk starts at 0 through the seat's own KV
        best.groups.clear();
        best.draft_groups.clear();

        if (group_tokens > 0 && state.draft_groups.size() == state.groups.size()) {
            // windows are positions: past a media chunk the shared prefix spans fewer of them than tokens
            const size_t lcp_pos  = prompt.tokens.has_media() ? (size_t) prompt.tokens.n_pos_of((size_t) lcp) : (size_t) lcp;
            const size_t n_shared = l2_list_ids_for(state.groups, (int) (lcp_pos / (size_t) group_tokens));

            best.groups.assign(state.groups.begin(), state.groups.begin() + n_shared);
            best.draft_groups.assign(state.draft_groups.begin(), state.draft_groups.begin() + n_shared);
        }
    }

    return best;
}


// a punch the request thread left for a pass in flight, run on the writer's thread between jobs: the lock a
// batch holds is free here, and the writer is the only thing that takes it, so this never waits for anyone
// and no request thread ever waits for a batch. Called after every job and before the worker leaves
void server_prompt_cache::punch_pending_now() {
    struct target {
        cache_pack_store * store;
        const char      * what;
    };

    for (const auto & t : { target { packs.get(), "row groups" }, target { packs_ckpt.get(), "checkpoint states" } }) {
        if (t.store == nullptr || !t.store->punch_pending()) {
            continue;
        }

        std::string err;

        const size_t got = t.store->reclaim(err);

        if (!err.empty()) {
            SRV_WRN(" - L2: reclaiming %s: %s\n", t.what, err.c_str());
        }

        if (got > 0) {
            SRV_INF(" - L2: punched %.3f MiB of %s no record names, the punch the last pass deferred (%s)\n",
                    got / (1024.0 * 1024.0), t.what, t.store->summary().c_str());
        }
    }
}

void server_prompt_cache::mover_worker() {
    for (;;) {
        std::shared_ptr<l2_fetch_job> job;
        {
            std::unique_lock<std::mutex> lk(mover_mtx);
            mover_cv.wait(lk, [&] { return mover_stop || !mover_queue.empty(); });
            if (mover_stop && mover_queue.empty()) {
                return;
            }
            if (mover_queue.empty()) {
                continue;
            }
            job = std::move(mover_queue.front());
            mover_queue.pop_front();
            queue_bytes -= std::min(queue_bytes, job->bytes);
        }

        if (mover_stop.load()) {
            job->ok   = false;   // stopping: the job is never read, and its task must be released, not held
            job->done = true;
            continue;
        }

        // the read itself: the same body the live path runs, with its bytes landing in the job's staging. No
        // llama_* call, no cache list, no yield into the task queue - nothing here belongs to the loop
        l2_sink sink;
        sink.main         = &job->main;
        sink.drft         = &job->drft;
        sink.tail         = &job->tail;
        sink.drft_tail    = &job->drft_tail;
        sink.ckpts        = &job->ckpts;
        sink.entry_prompt = false;   // no entry prompt to consult: install_groups() merges the list

        const int64_t t0 = ggml_time_us();
        // [idle-progress] the units and the peer bytes this read counts are taken back if the arena refuses it
        const cache_read_attempt attempt;
        try {
            job->ok = unspill_meta(job->meta, sink, /*yield_units*/ false, &job->corrupt);
            job->arena_full = !job->ok && l2_arena_refused_tl;
            job->peer_down  = !job->ok && l2_peer_down_tl;
            if (job->arena_full) {
                attempt.refused();
            }
        } catch (const std::exception & e) {
            job->ok  = false;
            job->err = e.what();
        }
        job->t_read_ms  = (ggml_time_us() - t0) / 1000.0;
        job->t_done_ms  = ggml_time_ms();

        // what the read actually holds, which is what the staging budget must account for: the reservation at
        // submit is the record's size, and the sections it carried are the truth
        size_t real = job->main.size() + job->drft.size() + job->tail.size() + job->drft_tail.size();
        for (const auto & ck : job->ckpts) {
            real += ck->data_tgt.size() + ck->data_dft.size() + ck->data_spec.size();
        }

        {
            // done is set HERE, under the same lock that carries the correction: a loop that saw done first could
            // drop the job, and the correction would then add bytes back that nothing owns - the staging count
            // drifting up until every restore falls back to the loop
            std::unique_lock<std::mutex> lk(mover_mtx);
            stage_bytes -= std::min(stage_bytes.load(), job->bytes);
            job->bytes = real;
            stage_bytes += real;
            const size_t peak = stage_bytes_peak.load();
            if (stage_bytes.load() > peak) {
                stage_bytes_peak = stage_bytes.load();
            }
            job->done = true;
            mover_done++;
        }
        if (job->watch) {
            job->watch->done.store(job->watch->total.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        mover_cv.notify_all();

        // the loop may be asleep with nothing to do: the task that asked for these bytes is deferred, and only
        // update_slots() polls for the completion. Wake it, the same way any other task would
        SRV_DBG(" - L2: a staged read is ready (key %016llx, %zu bytes) - waking the loop\n",
                (unsigned long long) job->key, job->bytes);
        if (fetch_wake) {
            fetch_wake();
        }
    }
}

uint64_t server_prompt_cache::fetch_key(const server_prompt_cache_state & st) {
    // the record's identity, cheap: a rewrite lands at the same path with the same groups, so those two plus
    // the token count are what tells a finished read the entry it was started for
    uint64_t h = 0xcbf29ce484222325ull;
    for (const char c : st.spill_path) {
        h ^= (uint8_t) c;
        h *= 0x100000001b3ull;
    }
    h ^= (uint64_t) st.prompt.n_tokens();
    h *= 0x100000001b3ull;
    for (const auto & g : st.groups) {
        h ^= g.hash_lo;
        h *= 0x100000001b3ull;
        h ^= g.hash_hi;
        h *= 0x100000001b3ull;
    }
    // [restore-slice] the top bit names a sliced install (install_key_bit), and a raw hash lands there for about
    // one record path in two: the launch then holds the seat for an install that does not exist, and the read's
    // task is never launched again. The bit belongs to the install keys; 63 hash bits still tell records apart.
    return h & ~install_key_bit;
}

std::shared_ptr<server_prompt_cache::l2_fetch_job> server_prompt_cache::find_fetch(const server_prompt_cache_state & st) const {
    const uint64_t key = fetch_key(st);
    std::unique_lock<std::mutex> lk(const_cast<std::mutex &>(mover_mtx));
    for (const auto & job : mover_live) {
        if (job->key == key) {
            return job;
        }
    }
    return nullptr;
}

std::shared_ptr<server_prompt_cache::l2_fetch_job> server_prompt_cache::submit_fetch(const server_prompt_cache_state & st,
                                                                                    int want_depth) {
    // [queue-pos] the task asking now is told its read is under way, also when another task started it
    const auto watch_read = [&](const std::shared_ptr<l2_fetch_job> & job) {
        if (watch_next) {
            job->watch = watch_next;
            watch_next->restoring(st.from_peer ? 3 : 2, job->done ? (int64_t) st.prompt.n_tokens() : 0,
                                  (int64_t) st.prompt.n_tokens());
        }
    };
    if (auto job = find_fetch(st)) {
        watch_read(job);
        return job;
    }

    // the staging is host RAM held for a read nobody may install: bounded, and counted. Past the cap the caller
    // does the read on the loop instead - slower for everyone, never unbounded
    // the record's size; a record this process just spilled may not have it yet, so a token is given a floor of
    // 1 KiB - the cap is a soft bound and the reservation is corrected to what the read actually holds
    const size_t need = std::max<size_t>(st.spill_bytes, (size_t) st.prompt.n_tokens() * 1024);
    {
        std::unique_lock<std::mutex> lk(mover_mtx);
        if (stage_bytes_cap > 0 && stage_bytes + need > stage_bytes_cap) {
            SRV_INF(" - L2: staging is full (%.1f of %.1f MiB, this read needs %.1f) - reading on the loop\n",
                    stage_bytes / 1048576.0, stage_bytes_cap / 1048576.0, need / 1048576.0);
            return nullptr;
        }
    }

    auto job = std::make_shared<l2_fetch_job>();
    job->meta  = l2_record_meta::of(st);
    job->key   = fetch_key(st);
    const bool ladder = ladder_cut_next >= 0 && ladder_cut_next == want_depth;
    ladder_cut_next   = -1;
    if (peer_whole || ladder) {
        job->meta.want_depth = want_depth;
        job->meta.ladder_cut = ladder;
    }
    job->bytes = need;
    watch_read(job);

    {
        std::unique_lock<std::mutex> lk(mover_mtx);
        mover_live.push_back(job);
        mover_queue.push_back(job);
        stage_bytes += job->bytes;
        queue_bytes += job->bytes;
        note_mover_live();
        const size_t peak = stage_bytes_peak.load();
        if (stage_bytes.load() > peak) {
            stage_bytes_peak = stage_bytes.load();
        }
    }
    mover_cv.notify_one();

    return job;
}

const server_prompt_cache_state * server_prompt_cache::best_for(const server_tokens & tokens, const server_lora_id & lora) const {
    server_prompt empty;
    int      lcp = 0;
    const auto it = find_better(empty, tokens, lora, lcp);
    return it == states.cend() ? nullptr : &*it;
}

bool server_prompt_cache::fetch_ready(uint64_t key) const {
    if (key == 0) {
        return true;
    }
    if ((key & install_key_bit) != 0) {
        // [restore-slice] an install, not a staged read: the task waits until the sequence it asked for is filled
        // (or the install ended some other way)
        return install_ready(key);
    }
    std::unique_lock<std::mutex> lk(const_cast<std::mutex &>(mover_mtx));
    for (const auto & job : mover_live) {
        if (job->key == key) {
            // done, good or bad: a failed read still has to release the task, which then finds a miss in load()
            // and prefills. Only an unfinished read holds a task
            return job->done;
        }
    }
    // the job is gone: its bytes are not coming, so the task must not be held for it
    return true;
}

uint64_t server_prompt_cache::submit_fetch_key(const server_prompt_cache_state & st) {
    const auto job = submit_fetch(st);
    return job ? job->key : 0;
}

size_t server_prompt_cache::poll_fetches() {
    std::unique_lock<std::mutex> lk(mover_mtx);
    const size_t n = mover_done;
    mover_done = 0;
    return n;
}

void server_prompt_cache::stage_release(const std::shared_ptr<l2_fetch_job> & job) {
    // the only place a job's bytes are given back: whoever drops the last reference to an installed or
    // abandoned read frees its accounting with it
    if (!job) {
        return;
    }
    std::unique_lock<std::mutex> lk(mover_mtx);
    const size_t cur = stage_bytes.load();
    stage_bytes -= std::min(cur, job->bytes);
    job->bytes = 0;
}

void server_prompt_cache::drop_fetch(const std::shared_ptr<l2_fetch_job> & job) {
    if (!job) {
        return;
    }
    stage_release(job);
    std::unique_lock<std::mutex> lk(mover_mtx);
    mover_live.erase(std::remove(mover_live.begin(), mover_live.end(), job), mover_live.end());
    note_mover_live();
}

// [row-prefetch] how many read-aheads share the arena, and how long one may hold its bytes without being claimed
static size_t row_prefetch_max() {
    static const size_t n = [] {
        const char * env = std::getenv("LLAMA_SERVER_ROW_PREFETCH_MAX");
        return env != nullptr && *env != '\0' ? (size_t) std::max(1LL, std::min(64LL, std::atoll(env))) : (size_t) 8;
    }();
    return n;
}

static int64_t row_prefetch_ttl_ms() {
    static const int64_t ms = [] {
        const char * env = std::getenv("LLAMA_SERVER_ROW_PREFETCH_TTL_MS");
        return env != nullptr && *env != '\0' ? std::max<int64_t>(0, std::atoll(env)) : (int64_t) 120000;
    }();
    return ms;
}

// [row-prefetch] start reading a deferred restore's rows now. The arena is made once, at the first prefetch, from
// the size of the record's groups, and never grows: a stream that finds it full waits for a buffer to come back
bool server_prompt_cache::prefetch_rows(const server_prompt_cache_state & st, int task_id) {
    if (restore_prefetch_bytes == 0 || st.groups.empty() || st.resident) {
        return false;
    }

    // [row-prefetch] a stream already reading these exact groups is the one to keep: a peer refresh re-indexes a
    // record under a new uid, and starting its read again from group 0 threw away the arena it had filled (lu3:
    // 154 GB fetched in 1.5 h, the same record read again on every peer refresh)
    for (auto it = row_prefetches.begin(); it != row_prefetches.end(); ++it) {
        if (it->groups == st.groups) {
            it->uid = st.uid; // the entry this read is for now
            if (task_id != 0 && (it->task_id == 0 || !task_waiting_id || !task_waiting_id(it->task_id))) {
                it->task_id = task_id;
            }
            return true;
        }
    }
    // [row-prefetch] an index view has no uid (0): only a named entry can be the one a live read is for
    for (auto it = row_prefetches.begin(); it != row_prefetches.end(); ++it) {
        if (st.uid != 0 && it->uid == st.uid) {
            it->s->cancel();
            row_prefetches.erase(it);
            note_row_prefetches();
            break;
        }
    }

    cache_pack_store * store = st.from_peer ? peer_store(false) : packs.get();
    if (store == nullptr) {
        return false;
    }

    if (!prefetch_pool) {
        size_t gmax = 0;
        for (const auto & g : st.groups) {
            cache_pack_store::located_group l;
            if ((g.hash_hi != 0 || g.hash_lo != 0) && store->locate_one(g, l)) {
                gmax = std::max(gmax, (size_t) cache_pack_store::align_up(l.size));
                break;
            }
        }
        if (gmax == 0) {
            return false;
        }
        const size_t cap = cache_buf_pool::size_class(gmax + gmax / 8);
        const size_t n   = std::max<size_t>(1, restore_prefetch_bytes / cap);
        prefetch_pool = std::make_unique<cache_buf_pool>(n, cap);
        SRV_INF(" - L2: [row-prefetch] arena of %zu buffers of %.3f MiB\n", n, cap / (1024.0 * 1024.0));
    }

    // [row-prefetch] each read-ahead reserves a full share of the arena for as long as it is live: at most
    // row_prefetch_max() share the arena, and one that cannot get its share does not start (lu2 01-01: the first
    // took the whole arena and the next read waited 387 s for a buffer with the disk idle)
    const size_t cap   = prefetch_pool->max_buf_bytes();
    const size_t arena = prefetch_pool->max_idle_bytes();
    if (cap == 0) {
        return false;
    }
    const size_t share = std::min(arena, std::max<size_t>(cap, arena / row_prefetch_max()));
    size_t reserved = 0;
    size_t in_use   = 0;
    for (const auto & p : row_prefetches) {
        reserved += p.budget;
        in_use   += p.s ? p.s->held_bytes() : 0;
    }
    const size_t idle = prefetch_pool->bytes_idle_now();
    // free for a new read-ahead: the idle buffers plus what the live ones hold past their own reservations
    if (idle + in_use < reserved + share) {
        return false;
    }
    const size_t budget = share;

    row_prefetch pf;
    pf.uid     = st.uid;
    pf.groups  = st.groups;
    pf.task_id = task_id;
    pf.budget  = budget;
    pf.t_ms    = ggml_time_ms();
    pf.s      = std::make_unique<cache_pack_store::stream>();

    if (!pf.s->begin(*store, st.groups, st.groups.size(), prefetch_pool.get(), /*no_wait =*/ false, budget)) {
        return false;
    }

    n_row_prefetch_started++;
    SRV_INF(" - L2: [row-prefetch] reading the %zu row groups of the %d-token record into the arena\n",
            st.groups.size(), (int) st.prompt.n_tokens());
    SRV_DBG("%s", "__TEST_TAG_ROW_PREFETCH__\n");

    row_prefetches.push_back(std::move(pf));
    note_row_prefetches();
    return true;
}

std::unique_ptr<cache_pack_store::stream> server_prompt_cache::take_row_prefetch(const server_prompt_cache_state & st) {
    auto it = row_prefetches.end();
    if (st.uid != 0) {
        it = std::find_if(row_prefetches.begin(), row_prefetches.end(), [&](const row_prefetch & p) {
            return p.uid == st.uid;
        });
    }
    if (it == row_prefetches.end() || it->groups != st.groups) {
        // [row-prefetch] a read of these exact groups serves the entry whatever uid the peer refresh gave it, and
        // an index view has no uid to match on: a read for other groups is another record's and is left alone
        it = std::find_if(row_prefetches.begin(), row_prefetches.end(), [&](const row_prefetch & p) {
            return p.groups == st.groups;
        });
    }
    if (it == row_prefetches.end()) {
        return nullptr;
    }
    std::unique_ptr<cache_pack_store::stream> s = std::move(it->s);
    const bool same = it->groups == st.groups;
    const int64_t age = ggml_time_ms() - it->t_ms;
    row_prefetches.erase(it);
    note_row_prefetches();
    if (!same || s == nullptr || !s->started() || s->failed_now()) {
        if (s) {
            s->cancel();
        }
        return nullptr;
    }
    n_row_prefetch_used++;
    // the groups still to read come from the shared read pool: the arena's buffers are held by restores that
    // wait for cells, and an install waiting on them held its seat while they waited for it (lu2 12-28 22:53)
    if (cache_pack_store * store = st.from_peer ? peer_store(false) : packs.get()) {
        s->use_pool(store->buf_pool());
    }
    SRV_INF(" - L2: [row-prefetch] the install starts on rows read ahead for %lld ms\n", (long long) age);
    SRV_DBG("%s", "__TEST_TAG_ROW_PREFETCH_USED__\n");
    return s;
}

// a prefetch whose entry is gone, whose task stopped waiting, or that nobody claimed within the TTL gives its arena
// back
void server_prompt_cache::prune_row_prefetches() {
    if (row_prefetches.empty()) {
        return;
    }
    const int64_t now = ggml_time_ms();
    const int64_t ttl = row_prefetch_ttl_ms();
    for (auto it = row_prefetches.begin(); it != row_prefetches.end();) {
        // [row-prefetch] alive by its groups as well as its uid: a peer refresh re-indexes the record under a new
        // uid, and the read-ahead of the same bytes is not dropped and restarted for it
        const bool alive = std::any_of(states.begin(), states.end(), [&](const server_prompt_cache_state & st) {
            return (st.uid != 0 && st.uid == it->uid) || st.groups == it->groups;
        });
        // a cancelled, answered or relaunched task wants nothing from it: the arena goes to the next restore now
        const bool wanted = it->task_id == 0 || !task_waiting_id || task_waiting_id(it->task_id);
        if (!alive || !wanted || (ttl > 0 && now - it->t_ms > ttl)) {
            it->s->cancel();
            it = row_prefetches.erase(it);
            note_row_prefetches();
        } else {
            ++it;
        }
    }
}

void server_prompt_cache::prune_fetches() {
    prune_row_prefetches();

    // a staged read is dropped when nobody can install it any more: its entry is gone (reaped, rewritten, or a
    // relaunch picked another one), or it finished and was never claimed. A job whose record is still there and
    // whose task is deferred is kept - the TTL only bounds the ones that will never be read again.
    // Cheap enough to skip: nothing live, or less than half a second since the last pass
    {
        std::unique_lock<std::mutex> lk(mover_mtx);
        if (mover_live.empty()) {
            return;
        }
        const int64_t now_ms = ggml_time_ms();
        if (t_last_prune_ms != 0 && now_ms - t_last_prune_ms < 500) {
            return;
        }
        t_last_prune_ms = now_ms;
    }
    const int64_t now = ggml_time_ms();
    std::vector<std::shared_ptr<l2_fetch_job>> gone;

    {
        std::unique_lock<std::mutex> lk(mover_mtx);
        for (const auto & job : mover_live) {
            if (!job->done || now - job->t_done_ms < stage_ttl_ms) {
                continue;
            }
            gone.push_back(job);
        }
    }

    for (const auto & job : gone) {
        // is anyone still waiting for these bytes? A deferred task carries the key of the read it waits for, and
        // that is the only thing that will install it. No such task - cancelled, relaunched onto another entry,
        // answered - and the bytes are dead weight, whatever the entry still says
        if (task_waiting && task_waiting(job->key)) {
            continue;
        }
        SRV_INF(" - L2: dropped a staged read nobody will install (%.1f MiB)\n", job->bytes / 1048576.0);
        drop_fetch(job);
    }
}

void server_prompt_cache::open_peers() {
    // eager, and on the loop, before anything can read through the peers: peer_store()'s first call is what
    // opens them and it must not happen on the mover thread
    if (!disk_peers.empty()) {
        (void) peer_store(false);
        (void) peer_store(true);
    }

    // the peers' directories are read at startup, by index_disk() right after this: the first miss does not pay for a listing that finds what that pass indexed
    peer_listed_us = ggml_time_us();
}

void server_prompt_cache::start_mover() {
    if (!mover_threads.empty()) {
        return;
    }
    mover_stop  = false;
    queue_bytes = 0;
    // a pool, not one thread: two conversations coming back at once must read at once, or the second waits for
    // the first's whole record - which is the stall this whole path exists to remove
    for (int i = 0; i < 4; ++i) {
        mover_threads.emplace_back([this] { mover_worker(); });
    }
}

void server_prompt_cache::stop_mover() {
    if (mover_threads.empty()) {
        return;
    }
    {
        std::unique_lock<std::mutex> lk(mover_mtx);
        mover_stop = true;
        // a read that has not started is abandoned here rather than finished: shutdown and the sleep path wait for
        // this thread, and a queue of records read for tasks nobody will serve is exactly what must not be waited
        // for. Each one is marked failed, so a task still holding its key is released rather than held
        for (const auto & job : mover_queue) {
            job->done = true;
            job->ok   = false;
        }
        stage_bytes -= queue_bytes;
        queue_bytes = 0;
        for (const auto & job : mover_queue) {
            job->bytes = 0;   // accounted for here; a later drop_fetch must not subtract it again
        }
        mover_queue.clear();
    }
    mover_cv.notify_all();
    for (auto & t : mover_threads) {
        if (t.joinable()) {
            t.join();
        }
    }
    mover_threads.clear();
}

// the record's payload behind its header: sections, manifest and trailer (v7+), or the blocks back to back. One body
// for the file and for a record forwarded to its owner
template <typename Out>
static void l2_write_record_body(Out & f, server_prompt_cache::l2_write_job & job_ref) {
    auto * job = &job_ref;
    if (job->version >= L2_SPILL_VERSION_SECTIONS) {
        // the payload as sections, then the manifest that says where they are and how long the file
        // is, then the fixed trailer that says where the manifest is. Last, so that a write which did
        // not finish has no manifest to be believed by
        l2_section_writer_t<Out> sec(f, (uint64_t) job->header.size());

        // [stream] a section a producer reads from the sequence: a short one leaves the stream bad, so the file
        // is not finished and its .tmp goes
        const auto put = [&](uint32_t id, const common_state_buf & buf, const l2_stream_src * src) {
            if constexpr (std::is_same_v<Out, std::ostream>) {
                if (src != nullptr) {
                    if (!sec.put_src(id, *src)) {
                        f.setstate(std::ios::badbit);
                    }
                    return;
                }
            } else {
                GGML_ASSERT(src == nullptr && "a streamed record is only written to a file");
            }
            sec.put(id, buf);
        };

        put(L2_SECTION_MAIN, job->main, job->src ? &job->src->main : nullptr);
        put(L2_SECTION_DRFT, job->drft, job->src ? &job->src->drft : nullptr);
        sec.put(L2_SECTION_CKPT, job->ckpt);

        if (job->has_tail) {
            put(L2_SECTION_TAIL, job->tail, job->src ? &job->src->tail : nullptr);
        }

        if (job->bytes_drft_tail > 0) {
            put(L2_SECTION_DRFT_TAIL, job->drft_tail, job->src ? &job->src->drft_tail : nullptr);
        }

        const std::string manifest = l2_make_manifest(job->version, sec.refs, sec.offset);

        f.write(manifest.data(), (std::streamsize) manifest.size());

        const uint64_t manifest_len = manifest.size();
        f.write(reinterpret_cast<const char *>(&manifest_len), sizeof(manifest_len));
        f.write(reinterpret_cast<const char *>(&L2_TRAILER_MAGIC), sizeof(L2_TRAILER_MAGIC));

        // [l2-wear] the manifest and trailer a record's payload is wrapped in. Small beside the state,
        // and the part no restore ever reads; the header that precedes them is counted with the job
        job->bytes_meta = manifest.size() + sizeof(uint64_t) + sizeof(uint32_t);
    } else {
        GGML_ASSERT(job->src == nullptr && "a streamed record is written as sections");
        l2_write_vec(f, job->main);
        l2_write_vec(f, job->drft);
        l2_write_vec(f, job->ckpt); // the carried checkpoint states, empty when none were picked

        if (job->has_tail) {
            // v6: the rows between the last whole window and the tip, after everything a v5
            // record carried. A reader that does not know the block is there stops one block short
            l2_write_vec(f, job->tail);
        }
    }

}

void server_prompt_cache::l2_worker() {
    for (;;) {
        std::shared_ptr<l2_write_job> job;
        bool side = false;
        {
            std::unique_lock<std::mutex> lk(l2_mtx);
            l2_cv.wait(lk, [&] { return l2_stop || !l2_queue.empty() || side_pending(); });
            side = side_pending();
            if (!side) {
                if (l2_queue.empty()) {
                    lk.unlock();
                    punch_pending_now();
                    return; // stopping, nothing left
                }
                job = std::move(l2_queue.front());
                l2_queue.pop_front();
                l2_current = job;   // [shutdown-bound] what a stop past its bound names as still being written
                l2_cur_path = job->path;
            }
        }

        // [session-release] before the next job: a record of a released session is unlinked before a write queued
        // after the release can land under the same name
        if (side) {
            side_drain();
            continue;
        }

        l2_wear_batch = job->batch;
        // [spill-cost] the job's own wall time and the bytes it put on the disk are the write rate the worth gate
        // prices a round trip with. Taken here, on the writer thread, so a queue wait is not counted as a slow disk
        const int64_t t_spill_cost_us = ggml_time_us();

        if (job->plan) {
            // [stream] the rows read from the sequence, named and written; for a record its states and header too
            try {
                l2_stream_job(*job);
            } catch (const std::exception & err) {
                job->status = -1;
                job->err    = err.what();
            }
        } else {
            if (job->split_tgt && !l2_split(*job)) {
                job->status = -1;
                job->err    = "the state could not be split into row groups";
                job->new_groups.clear();
            }

            // [shard] a job that came back from an owner it could not reach names groups that may sit only in the
            // peers' stores: bring those home first, so the record that lands here names rows this box holds
            if (job->local_fallback) {
                l2_local_fallback_copy(*job);
            }

            // the groups go first: a record must not name rows the store does not hold
            l2_append_rows(*job);

            // the checkpoint states go the same way, and for the same reason: a record must not name a state the
            // store does not hold. One that cannot land fails the record like a row group does
            l2_append_ckpt(*job);
        }

        if (job->groups_only && job->status == 0) {
            job->status = 1; // the groups above are the whole job: there is no record behind them
        }

        if (job->status == 0 && !job->groups_only && !job->forward.empty()) {
            // [shard] the owner writes it: the checkpoint states it lacks and the record go there, nothing here
            l2_forward_record(*job);
        } else if (job->status == 0 && !job->groups_only) {
            // beside its name and renamed onto it: a reader opens this path from the index, and a write in place is
            // a name that exists before it is complete - and a write that fails unlinks the path, which another
            // entry of the same tokens may be reading
            const bool landed = l2_write_durable(job->path, disk_direct, job->err, [&](std::ostream & f) {
                f.write(job->header.data(), (std::streamsize) job->header.size());

                // test hook: a record that pauses after its header, so a test can look at the name while the file
                // behind it is still being filled
                if (const char * s = std::getenv("LLAMA_SERVER_L2_WRITE_STALL_MS")) {
                    f.flush();
                    std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(s)));
                }

                l2_write_record_body(f, *job);
                // [stream] read past the last byte and before the name: a sequence that changed leaves no record
                return f.good() && (!job->plan || job->s_valid());
            });

            if (!landed) {
                job->status = -1;
            } else {
                job->status = 1;
                // [shard] the takeover's record is here: the old owner drops the one it came from
                if (!job->release.owner.empty()) {
                    const std::string rname = std::filesystem::path(job->release.record).filename().string();
                    int         rstatus = 0;
                    std::string rreply;
                    std::string rerr;
                    const std::vector<std::pair<const void *, size_t>> body = { { rname.data(), rname.size() } };
                    if (cache_vfs_post(cache_vfs_base(job->release.owner), "/cache/v1/release", body, rstatus,
                                       rreply, rerr) && rstatus == 200) {
                        SRV_INF(" - L2: took over %d tokens; %s released %s\n", job->n_tokens,
                                job->release.owner.c_str(), rname.c_str());
                    } else {
                        SRV_WRN(" - L2: took over %d tokens, but %s did not release %s (%s%s): asked again later\n",
                                job->n_tokens, job->release.owner.c_str(), rname.c_str(), rerr.c_str(), rreply.c_str());
                        release_retry_add(job->release.owner, rname);
                    }
                }
            }
        }

        if (job->plan) {
            job->src = nullptr;
            job->s_srcs = l2_stream_sources();
            job->plan.reset();
            job->s_buf.reset();
        }

        // test hook: a slow disk. LLAMA_SERVER_L2_WRITE_DELAY_MS sleeps after every write, a chunk's pack append
        // or a record's file, so a test can see whether a write blocks the server thread or fills the permit
        if (job->status == 1) {
            if (const char * d = std::getenv("LLAMA_SERVER_L2_WRITE_DELAY_MS")) {
                std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(d)));
            }
        }

        // between jobs, with no batch in flight and before the result is visible to the server thread: a punch
        // the request thread had to leave runs here, where nothing waits for it. Done before the job is handed
        // back, so the server thread cannot see the finished pass and take the punch itself
        // [spill-cost] what this job wrote and how long it took, for the worth gate's write rate
        if (job->status == 1) {
            const size_t bytes_done = job->bytes + job->ckpt.size() + job->bytes_groups_written + job->bytes_draft_written +
                                      job->bytes_ckpt_written + job->bytes_drft_tail;
            spill_cost_saw_write(bytes_done, (ggml_time_us() - t_spill_cost_us) / 1000.0);
        }

        punch_pending_now();

        // the buffers go back with the result: the server thread decides what stays resident
        {
            std::lock_guard<std::mutex> lk(l2_mtx);
            l2_done.push_back(std::move(job));
            l2_current.reset();
            l2_cur_path.clear();
            l2_in_flight--;
        }
        l2_cv.notify_all();

        // poll_writes runs on an update, and an idle loop never makes one: a write that lands with every seat idle
        // would sit unapplied, its buffers mapped, until the next request
        if (write_wake) {
            write_wake();
        }
    }
}

// [l2-wear] one line an operator can read a day of production from: the tier's own bytes by kind and by what
// made the write happen, the records nobody read, and how deep the restores that used a checkpoint resumed. The
// MiB figures are cumulative since process start, so a gap in the log loses nothing - /metrics has the same ones
std::string server_prompt_cache::wear_line() const {
    const server_l2_wear w = wear_snapshot();

    const double M = 1024.0 * 1024.0;

    return string_format(
            "[l2-wear] written %.1f MiB | kind: header %.1f, main %.1f, draft %.1f, ckpt %.1f, rows %.1f, "
            "draft rows %.1f, chunk rows %.1f, tail %.1f | trigger: per-turn %.1f, idle %.1f, evict %.1f, "
            "shutdown %.1f, mirror %.1f, chunk %.1f, tip %.1f, ingest %.1f, periodic %.1f | records %llu, never read %llu (%.1f MiB) | "
            "checkpoint uses %llu (newest %llu, 2nd %llu, 3rd %llu, deeper %llu) | forwarded %.1f MiB, fetched %.1f MiB",
            w.written() / M,
            w.kind[L2_WEAR_HEADER] / M, w.kind[L2_WEAR_MAIN] / M, w.kind[L2_WEAR_DRAFT] / M,
            w.kind[L2_WEAR_CHECKPOINTS] / M, w.kind[L2_WEAR_ROWS] / M, w.kind[L2_WEAR_DRAFT_ROWS] / M,
            w.kind[L2_WEAR_CHUNK_ROWS] / M, w.kind[L2_WEAR_TAIL] / M,
            w.trigger[L2_WEAR_PER_TURN] / M, w.trigger[L2_WEAR_IDLE] / M, w.trigger[L2_WEAR_EVICT] / M,
            w.trigger[L2_WEAR_SHUTDOWN] / M, w.trigger[L2_WEAR_MIRROR] / M, w.trigger[L2_WEAR_CHUNK] / M,
            w.trigger[L2_WEAR_TIP] / M, w.trigger[L2_WEAR_INGEST] / M, w.trigger[L2_WEAR_PERIODIC] / M,
            (unsigned long long) w.records, (unsigned long long) w.records_never_read, w.bytes_never_read / M,
            (unsigned long long) w.ckpt_uses_total(), (unsigned long long) w.ckpt_uses[L2_WEAR_CKPT_NEWEST],
            (unsigned long long) w.ckpt_uses[L2_WEAR_CKPT_SECOND], (unsigned long long) w.ckpt_uses[L2_WEAR_CKPT_THIRD],
            (unsigned long long) w.ckpt_uses[L2_WEAR_CKPT_DEEPER],
            wear_forwarded.load() / M, cache_vfs_stats().bytes.load() / M) +
        string_format(" | class: interactive %.1f, batch %.1f MiB | restores: ram %llu, disk %llu | "
            "ram: %llu of %llu entries resident (%.1f MiB, budget %.0f of %.0f), dropped unwritten %llu (%.1f MiB), "
            "written to evict %llu | periodic writes %llu | "
            "%.3f MiB/token over %llu tokens",
            w.class_bytes[0] / M, w.class_bytes[1] / M,
            (unsigned long long) w.restores_ram, (unsigned long long) w.restores_disk,
            (unsigned long long) w.ram_resident, (unsigned long long) w.ram_entries, w.ram_resident_bytes / M,
            w.ram_budget / M, w.ram_budget_cfg / M,
            (unsigned long long) w.ram_dropped, w.ram_dropped_bytes / M, (unsigned long long) w.ram_evicted_written,
            (unsigned long long) w.periodic_writes,
            w.tokens_processed > 0 ? w.written() / M / (double) w.tokens_processed : 0.0,
            (unsigned long long) w.tokens_processed) +
         // [spill-cost] what the write gates kept off the disk, by gate, on the same line as everything they kept
         string_format(" | refused: retention %llu (%.1f MiB), worth %llu (%.1f MiB), budget %llu (%.1f MiB)",
             (unsigned long long) w.refused_n[L2_GATE_RETENTION], w.refused[L2_GATE_RETENTION] / M,
             (unsigned long long) w.refused_n[L2_GATE_WORTH], w.refused[L2_GATE_WORTH] / M,
             (unsigned long long) w.refused_n[L2_GATE_BUDGET], w.refused[L2_GATE_BUDGET] / M) +
         string_format(" | rewrites skipped %llu", (unsigned long long) wear_rewrites_skipped.load()) + wire_line();
}

// [wire] [stripe] what fetches cost on the wire and which paths carried them; empty unless a fetch was compressed,
// a fetch was served compressed, or a peer has more than one path
std::string server_prompt_cache::wire_line() const {
    const auto & st = cache_vfs_stats();
    const double M  = 1024.0 * 1024.0;

    std::string out;

    if (st.bytes_wire.load() != st.bytes.load()) {
        out += string_format(" | wire in %.1f MiB (%.3f), unz %.0f ms", st.bytes_wire.load() / M,
                             st.bytes.load() > 0 ? (double) st.bytes_wire.load() / st.bytes.load() : 0.0,
                             st.us_unz.load() / 1000.0);
    }
    if (st.served_raw.load() > 0) {
        out += string_format(" | served z %.1f -> %.1f MiB (%.3f), z %.0f ms", st.served_raw.load() / M,
                             st.served_wire.load() / M, (double) st.served_wire.load() / st.served_raw.load(),
                             st.us_z.load() / 1000.0);
    }

    const std::string paths = cache_vfs_path_summary();
    if (!paths.empty()) {
        out += " | paths " + paths;
    }

    return out;
}

// [stream] a plan section through the job's bounce, every piece to `put`
static bool l2_plan_put(server_prompt_cache::l2_write_job & job, int32_t sec, const std::function<bool(const void *, size_t)> & put) {
    static const llama_state_push_fn tramp = [](void * ud, const uint8_t * p, size_t n) {
        return (*static_cast<const std::function<bool(const void *, size_t)> *>(ud))(p, n);
    };
    return llama_state_plan_read(job.plan.get(), sec, job.s_buf.get(), CACHE_DIRECT_BUF_CAP, tramp,
                                 const_cast<std::function<bool(const void *, size_t)> *>(&put));
}

static l2_stream_src l2_plan_src(server_prompt_cache::l2_write_job & job, int32_t sec, size_t n) {
    l2_stream_src src;
    src.n = n;
    if (n > 0) {
        src.produce = [&job, sec](const l2_stream_put & put) { return l2_plan_put(job, sec, put); };
    }
    return src;
}

void server_prompt_cache::l2_stream_job(l2_write_job & job) {
    static const llama_state_push_fn hash_push = [](void * ud, const uint8_t * p, size_t n) {
        XXH3_128bits_update(static_cast<XXH3_state_t *>(ud), p, n);
        return true;
    };

    job.s_buf.reset(cache_direct_buf_take());
    if (!job.s_buf) {
        n_wt_stream_busy++;
        job.status = -1;
        job.err    = "no direct-write buffer is free";
        return;
    }
    llama_state_plan * plan = job.plan.get();
    const bool fwd = !job.forward.empty();
    cache_pack_store * fwd_rows = job.s_fwd_rows;
    const std::function<bool()> valid = [&job]() { return job.s_valid(); };
    std::vector<cache_group_id> one(1);

    // each run read once to name it, and again into its pack only when the store lacks it
    const auto name = [&](const l2_write_job::stream_run & r, bool dft) -> bool {
        const int32_t sec  = dft ? r.sec_dft : r.sec_tgt;
        const size_t  sz   = dft ? r.sz_dft : r.sz_tgt;
        auto &        list = dft ? job.draft_groups : job.groups;

        cache_group_id id;
        id.key.pos_lo   = r.run.p0;
        id.key.n_window = job.s_window;
        if (sz == 0) {
            list.push_back(id);
            return true;
        }
        XXH3_state_t st;
        XXH3_128bits_reset(&st);
        if (!llama_state_plan_read(plan, sec, job.s_buf.get(), CACHE_DIRECT_BUF_CAP, hash_push, &st)) {
            job.err = "a row group could not be read";
            return false;
        }
        const XXH128_hash_t h = XXH3_128bits_digest(&st);
        id.hash_lo = h.low64;
        id.hash_hi = h.high64;
        list.push_back(id);

        if (fwd) {
            if (!fwd_has(fwd_rows, id)) {
                job.s_sends.push_back({ id, sec, sz });
            }
            return true;
        }
        if (packs->exists_and_pin(id)) {
            return true;
        }
        // promised before it is written, as a staged job's groups are; poll_writes lets go of the whole list
        one[0] = id;
        packs->pin(one);
        bool dedup = false, busy = false;
        const bool ok = packs->append_stream(id, sz, [&](uint8_t * b, size_t cap, const cache_pack_store::stream_put & put) {
            static const llama_state_push_fn tramp = [](void * ud, const uint8_t * p, size_t n) {
                return (*static_cast<const cache_pack_store::stream_put *>(ud))(p, n);
            };
            return llama_state_plan_read(plan, sec, b, cap, tramp, const_cast<cache_pack_store::stream_put *>(&put));
        }, dedup, busy, job.err, valid);
        if (!ok) {
            n_wt_stream_busy += busy ? 1 : 0;
            return false;
        }
        if (!dedup) {
            job.wrote.push_back(id);
            if (dft) {
                job.n_draft_new++;
                job.bytes_draft_written += sz;
            } else {
                job.n_groups_new++;
                job.bytes_groups_written += sz;
            }
        }
        return true;
    };

    bool ok = true;
    for (const auto & r : job.s_runs) {
        ok = name(r, false) && (!job.s_draft_rows || name(r, true));
        if (!ok) {
            break;
        }
    }
    if (ok && !job.s_valid()) {
        ok      = false;
        job.err = "the sequence changed under the read";
    }
    if (ok && fwd) {
        ok = l2_stream_forward_rows(job);
    }
    if (!fwd) {
        wear_add(job.groups_only ? L2_WEAR_CHUNK_ROWS : L2_WEAR_ROWS, job.trigger, job.bytes_groups_written);
        wear_add(L2_WEAR_DRAFT_ROWS, job.trigger, job.bytes_draft_written);
    }
    if (!ok) {
        job.status = -1;
        if (job.err.empty()) {
            job.err = "the streamed rows did not land";
        }
        return;
    }
    if (job.groups_only) {
        return;
    }

    if (l2_list_split(job.groups)) {
        job.version = std::max(job.version, L2_SPILL_VERSION_ROWS);
    }
    if (!fwd) {
        l2_append_ckpt(job);
        if (job.status != 0) {
            return;
        }
    }
    job.header = l2_make_header(job.version, job.s_hdr, job.s_packed, job.ckpt_sizes, &job.groups, &job.ckpt_named,
                                job.s_draft_rows ? &job.draft_groups : nullptr);
    job.s_srcs.main      = l2_plan_src(job, job.s_sec_main, job.s_main);
    job.s_srcs.drft      = l2_plan_src(job, job.s_sec_drft, job.s_drft);
    job.s_srcs.tail      = l2_plan_src(job, job.s_sec_tail, job.s_tail);
    job.s_srcs.drft_tail = l2_plan_src(job, job.s_sec_drft_tail, job.s_drft_tail);
    job.src              = &job.s_srcs;
}

void server_prompt_cache::l2_append_ckpt(l2_write_job & job) {
    if (!packs_ckpt || job.new_ckpt_states.empty() || !job.forward.empty()) {
        return;
    }

    std::vector<cache_pack_store::group_write> batch;

    batch.reserve(job.new_ckpt_states.size());

    for (const auto & cs : job.new_ckpt_states) {
        batch.push_back(cache_pack_store::group_write { cs.first, cs.second.data(), cs.second.size() });
    }

    std::vector<char> deduped;
    std::vector<char> written;
    std::string       err;

    // a checkpoint state is the big write of a pass, and it goes to the device placement gave it; the
    // states of one record go to both devices at once
    const size_t n_dev = packs_ckpt->append_groups(batch, deduped, written, err);

    for (size_t i = 0; i < batch.size(); ++i) {
        if (!written[i]) {
            job.status = -1;
            job.err    = err.empty() ? "a checkpoint state did not land" : err;
            break;
        }

        if (!deduped[i]) {
            job.n_ckpt_new++;
            job.bytes_ckpt_written += batch[i].n;
            job.wrote_ckpt.push_back(batch[i].id);
        }
    }

    if (job.status == 0 && !batch.empty()) {
        SRV_INF(" - L2:   %zu checkpoint state%s went in through %zu device%s at once\n", batch.size(),
                batch.size() == 1 ? "" : "s", n_dev, n_dev == 1 ? "" : "s");
    }

    // [l2-wear] the same rule as the rows: a state is in the store whatever becomes of the record that
    // meant to name it, and a pass the tier superseded wrote these bytes all the same
    wear_add(L2_WEAR_CHECKPOINTS, job.trigger, job.bytes_ckpt_written);

    job.new_ckpt_states.clear();
}

void server_prompt_cache::l2_local_fallback_copy(l2_write_job & job) {
    if (job.status != 0) {
        return;
    }
    const auto copy = [&](cache_pack_store * local, cache_pack_store * peer, const std::vector<cache_group_id> & ids,
                          const std::vector<std::pair<cache_group_id, l2_bytes>> & staged, const char * what) {
        if (local == nullptr || ids.empty()) {
            return;
        }
        const auto is_staged = [&](const cache_group_id & id) {
            for (const auto & s : staged) {
                if (s.first == id) {
                    return true;
                }
            }
            return false;
        };
        std::vector<cache_group_id> missing;
        std::vector<std::vector<uint8_t>> payloads;
        for (const auto & id : ids) {
            if (id.hash_hi == 0 && id.hash_lo == 0) {
                continue;
            }
            if (local->exists_or_pinned(id) || is_staged(id)) {
                continue;
            }
            if (peer == nullptr) {
                job.status = -1;
                job.err    = std::string("no peer holds the ") + what + " this record names";
                return;
            }
            std::vector<uint8_t> bytes;
            std::string          err;
            if (!peer->read(id, bytes, true, err) || bytes.empty()) {
                job.status = -1;
                job.err    = std::string("the ") + what + " this record names is not in the peers' stores" +
                             (err.empty() ? "" : ": " + err);
                return;
            }
            missing.push_back(id);
            payloads.push_back(std::move(bytes));
        }
        if (missing.empty()) {
            return;
        }
        std::vector<cache_pack_store::group_write> batch;
        batch.reserve(missing.size());
        for (size_t i = 0; i < missing.size(); i++) {
            batch.push_back(cache_pack_store::group_write { missing[i], payloads[i].data(), payloads[i].size() });
        }
        std::vector<char> deduped, written;
        std::string       err;
        local->append_groups(batch, deduped, written, err);
        for (size_t i = 0; i < batch.size(); i++) {
            if (!written[i]) {
                job.status = -1;
                job.err    = err.empty() ? std::string("a ") + what + " did not land" : err;
                return;
            }
        }
    };
    // draft rows share new_groups with the target's, so one list of staged payloads covers both
    copy(packs.get(), peer_store(false), job.groups, job.new_groups, "row group");
    copy(packs.get(), peer_store(false), job.draft_groups, job.new_groups, "draft row group");
    copy(packs_ckpt.get(), peer_store(true), job.ckpt_named, job.new_ckpt_states, "checkpoint state");
}

// the rows a job staged go to the packs; a failure fails the job. A split job calls it once per batch
void server_prompt_cache::l2_append_rows(l2_write_job & job) {
    if (!job.forward.empty()) {
        l2_forward_rows(job);
        return;
    }

    // the groups go first: a record must not name rows the store does not hold. a group that
    // cannot land fails the snapshot the same way a failed record file does below, and the conversation in
    // RAM is unaffected - it never stopped owning its rows
    if (packs && !job.new_groups.empty()) {
        const size_t rows0  = job.bytes_groups_written;
        const size_t draft0 = job.bytes_draft_written;

        std::vector<cache_pack_store::group_write> batch;

        batch.reserve(job.new_groups.size());

        for (const auto & g : job.new_groups) {
            batch.push_back(cache_pack_store::group_write { g.first, g.second.data(), g.second.size() });
        }

        std::vector<char> deduped;
        std::vector<char> written;
        std::string       err;

        // the whole batch at once, one thread per device: a pass writes its groups to the devices it is
        // spread over, and reading them back one device at a time is what this store just stopped doing
        const size_t n_dev = packs->append_groups(batch, deduped, written, err);

        for (size_t i = 0; i < batch.size(); ++i) {
            if (!written[i]) {
                job.status = -1;
                job.err    = err.empty() ? "a group of rows did not land" : err;
                break;
            }

            if (deduped[i]) {
                continue;
            }

            // the draft's rows are staged in the same list: which of them a group is decides where the
            // count goes, not the store
            const bool is_draft = std::find_if(job.draft_groups.begin(), job.draft_groups.end(),
                    [&](const cache_group_id & id) { return id == batch[i].id; }) != job.draft_groups.end();

            if (is_draft) {
                job.n_draft_new++;
                job.bytes_draft_written += batch[i].n;
            } else {
                job.n_groups_new++;
                job.bytes_groups_written += batch[i].n;
            }

            job.wrote.push_back(batch[i].id);
        }

        if (job.status == 0 && !batch.empty()) {
            SRV_INF(" - L2:   %zu row group%s went in through %zu device%s at once\n", batch.size(),
                    batch.size() == 1 ? "" : "s", n_dev, n_dev == 1 ? "" : "s");
        }

        // [l2-wear] the rows are in the store whatever becomes of the record that meant to name them: a pass
        // whose entry goes while it runs, or one a later pass supersedes, wrote these bytes all the same, and
        // this is the only place that knows every one of them landed
        wear_add(job.groups_only ? L2_WEAR_CHUNK_ROWS : L2_WEAR_ROWS, job.trigger, job.bytes_groups_written - rows0);
        wear_add(L2_WEAR_DRAFT_ROWS, job.trigger, job.bytes_draft_written - draft0);

        // the payloads are dead whether they landed or not: the record names them by hash, and the store's
        // index holds what it needs
        job.new_groups.clear();
    }
}

bool server_prompt_cache::l2_split(l2_write_job & job) {
    try {
        return l2_split_inner(job);
    } catch (const common_state_buf_full &) {
        SRV_WRN("%s", " - L2: no room in the state arena to split this write now: the entry stays in RAM\n");
        return false;
    }
}

bool server_prompt_cache::l2_split_inner(l2_write_job & job) {
    const int gt = job.split_window;

    // windows are positions. A text prompt has one per token; media has fewer positions than tokens, so its windows
    // and tail run to the last position the blob holds instead
    int n_tokens = job.n_tokens;
    if (job.split_media) {
        llama_pos p_max = llama_state_blob_pos_max(job.split_tgt.get());
        if (job.split_dft) {
            p_max = std::max(p_max, llama_state_blob_pos_max(job.split_dft.get()));
        }
        if (p_max < 0) {
            return false;
        }
        n_tokens = (int) p_max + 1;
    }
    const int n_groups = n_tokens / gt;

    // held while the list is built, as write_through_groups holds what the store says it has: the job's own pin
    // below replaces them before they are let go
    std::vector<cache_group_id> held;

    // test hook: a small batch makes the batching visible at test scale
    static const size_t L2_SPLIT_BATCH_BYTES = [] {
        const char * e = std::getenv("LLAMA_SERVER_L2_SPLIT_BATCH_KIB");
        return e != nullptr ? std::max<size_t>(1, (size_t) std::atoi(e)) << 10 : 256ull << 20;
    }();
    size_t staged = 0;

    const auto stage = [&](const llama_state_blob * b, const llama_state_span_rows & run, std::vector<cache_group_id> & list) {
        const llama_pos p0 = run.p0;
        const llama_pos p1 = run.p1;

        cache_group_id id;
        id.key.pos_lo   = p0;
        id.key.n_window = gt;

        // hashed where it lies, the XXH3-128 hash128() computes over the copy: most windows are in the store
        // already, and only the ones it lacks are copied out
        XXH3_state_t * st = XXH3_createState();
        XXH3_128bits_reset(st);
        const size_t sz = llama_state_blob_visit_span_rows(b, p0, p1, run.r0, run.r1, [](void * ud, const uint8_t * p, size_t n) {
            XXH3_128bits_update(static_cast<XXH3_state_t *>(ud), p, n);
        }, st);
        const XXH128_hash_t h = XXH3_128bits_digest(st);
        XXH3_freeState(st);

        if (sz == 0) {
            return false;
        }

        id.hash_lo = h.low64;
        id.hash_hi = h.high64;

        list.push_back(id);

        if (!job.forward.empty()) {
            if (fwd_has(peer_store(false), id)) {
                return true;
            }
        } else if (packs->exists_and_pin(id)) {
            held.push_back(id);
            return true;
        }

        std::vector<char> buf(sz);

        if (llama_state_blob_get_data_span_rows(b, reinterpret_cast<uint8_t *>(buf.data()), sz, p0, p1, run.r0, run.r1) != sz) {
            return false;
        }

        job.bytes_groups += sz;
        job.new_groups.emplace_back(id, std::move(buf));
        staged += sz;

        // a conversation's first write is all new rows: in batches, so the copy beside the entry stays bounded
        if (staged >= L2_SPLIT_BATCH_BYTES) {
            l2_append_rows(job);
            staged = 0;
            if (job.status != 0) {
                return false;
            }
        }

        return true;
    };

    const auto copy_span = [&](const llama_state_blob * b, llama_pos p0, llama_pos p1, common_state_buf & dst) {
        const size_t sz = llama_state_blob_get_size_span(b, p0, p1);
        dst.resize(sz);
        return llama_state_blob_get_data_span(b, dst.data(), sz, p0, p1) == sz;
    };

    bool ok = true;

    // [rows] cut as the seat's writer cuts: a window holding more rows than positions goes in runs, both lists alike
    const uint32_t rows_cap = job.split_media && job.version >= L2_SPILL_VERSION_DRAFT ? l2_rows_cap(gt) : 0;

    std::vector<llama_state_span_rows> runs;
    std::vector<uint32_t>              rows(1);

    for (int g = 0; ok && g < n_groups; ++g) {
        const llama_pos p0 = (llama_pos) g * gt;

        rows[0] = 0;
        if (rows_cap > 0) {
            rows[0] = llama_state_blob_n_rows(job.split_tgt.get(), p0, p0 + gt);
            if (job.split_dft) {
                rows[0] = std::max(rows[0], llama_state_blob_n_rows(job.split_dft.get(), p0, p0 + gt));
            }
        }

        l2_window_runs(gt, g, rows, rows_cap, runs);

        for (size_t u = 0; ok && u < runs.size(); ++u) {
            ok = stage(job.split_tgt.get(), runs[u], job.groups);

            if (ok && job.split_dft) {
                ok = stage(job.split_dft.get(), runs[u], job.draft_groups);
            }
        }
    }

    if (ok && l2_list_split(job.groups)) {
        job.version = std::max(job.version, L2_SPILL_VERSION_ROWS);
    }

    const llama_pos p_tail0 = (llama_pos) n_groups * gt;

    if (ok) {
        const size_t sz = llama_state_blob_get_size_partial(job.split_tgt.get());
        job.main.resize(sz);
        ok = llama_state_blob_get_data_partial(job.split_tgt.get(), job.main.data(), sz) == sz;
    }
    if (ok && job.split_dft) {
        const size_t sz = llama_state_blob_get_size_partial(job.split_dft.get());
        job.drft.resize(sz);
        ok = llama_state_blob_get_data_partial(job.split_dft.get(), job.drft.data(), sz) == sz;
    }
    if (ok && n_tokens > p_tail0) {
        ok = copy_span(job.split_tgt.get(), p_tail0, n_tokens, job.tail);
        job.has_tail = ok;

        if (ok && job.split_dft) {
            ok = copy_span(job.split_dft.get(), p_tail0, n_tokens, job.drft_tail);
            job.bytes_drft_tail = job.drft_tail.size();
        }
    }

    // the job names these from here to its landing, as l2_enqueue pins a seat's list
    if (job.forward.empty()) {
        packs->pin(job.groups);
        packs->pin(job.draft_groups);
    }
    packs->unpin(held);

    if (ok) {
        job.header = l2_make_header(job.version, job.split_hdr, job.split_packed, job.ckpt_sizes, &job.groups,
                                    &job.ckpt_named, job.split_dft ? &job.draft_groups : nullptr);
        job.bytes  = job.main.size() + job.drft.size() + job.tail.size() + job.drft_tail.size();
    }

    // the source is the entry's own copy, still resident until this lands: nothing here needs it any more
    job.split_tgt.reset();
    job.split_dft.reset();
    job.split_src_main = common_state_buf();
    job.split_src_drft = common_state_buf();

    return ok;
}

void server_prompt_cache::l2_enqueue(std::shared_ptr<l2_write_job> job) {
    // pin what this job is on its way to name. The references a record gives are taken when it LANDS, in
    // poll_writes(); between the bytes reaching a pack and that moment an id an earlier record already named sits
    // at zero references, and a punch in that window would hand back rows the record about to land is naming - a
    // conversation whose record points at bytes that are not there. The pin is that reference, promised here and
    // handed to the entry when the record arrives
    if (packs && job->forward.empty()) {
        packs->pin(job->groups);
        packs->pin(job->draft_groups);
    }
    if (packs_ckpt && job->forward.empty()) {
        packs_ckpt->pin(job->ckpt_named);
    }

    // [pipeline-memory] the inline checkpoint copy is RAM this job holds until poll_writes() lets it go
    const size_t ckpt_bytes = job->ckpt.size();
    if (ckpt_bytes > 0) {
        const size_t now = l2_ckpt_inflight_bytes.fetch_add(ckpt_bytes) + ckpt_bytes;
        size_t peak = l2_ckpt_inflight_peak.load();
        while (peak < now && !l2_ckpt_inflight_peak.compare_exchange_weak(peak, now)) {
        }
    }

    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        if (!l2_thread.joinable()) {
            l2_thread = std::thread([this] { l2_worker(); });
        }
        l2_queue.push_back(std::move(job));
        l2_in_flight++;
    }
    l2_cv.notify_all();
    if (server_shutdown_begun()) {
        server_shutdown_set_writes(writes_in_flight_report());
    }
}

bool server_prompt_cache::write_progress(uint64_t uid, std::string & path, size_t & bytes) const {
    path.clear();
    bytes = 0;
    if (uid == 0) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        const auto match = [uid](const std::shared_ptr<l2_write_job> & j) { return j && j->uid == uid; };
        if (match(l2_current)) {
            path = l2_current->path;
        } else {
            for (const auto & j : l2_queue) {
                if (match(j)) {
                    path = j->path;
                    break;
                }
            }
        }
        if (path.empty()) {
            for (const auto & j : l2_done) {
                if (match(j)) {
                    path = j->path;
                    break;
                }
            }
        }
    }
    if (path.empty()) {
        return false;
    }
    struct stat st;
    const std::string tmp = path + ".tmp";
    if (::stat(tmp.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        bytes = (size_t) st.st_size;
    } else if (::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        bytes = (size_t) st.st_size;
    }
    return true;
}

void server_prompt_cache::poll_writes() {
    poll_ingest();
    poll_release();
    compact_sessions_log_if_due();

    std::vector<std::shared_ptr<l2_write_job>> done;
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        done.swap(l2_done);
    }
    // [pipeline-memory] the inline checkpoint copies those jobs were holding go with them
    {
        size_t ckpt_done = 0;
        for (const auto & job : done) {
            ckpt_done += job->ckpt.size();
        }
        if (ckpt_done > 0) {
            const size_t cur = l2_ckpt_inflight_bytes.load();
            l2_ckpt_inflight_bytes.store(cur > ckpt_done ? cur - ckpt_done : 0);
        }
    }
    n_writes_landed += done.size();
    // [stream] a pass that landed moves its seat's list and record point; one that did not lets the next pass go
    for (const auto & job : done) {
        if (job->s_seq < 0 || !job->streamed) {
            continue;
        }
        wt_stream_seqs.erase(job->s_seq);
        if (job->status != 1) {
            SRV_WRN(" - L2: [stream] the pass of sequence %d did not land (%s)\n", job->s_seq, job->err.c_str());
            continue;
        }
        n_wt_streamed++;
        bytes_wt_streamed += job->bytes + job->bytes_groups_written + job->bytes_draft_written + job->bytes_ckpt_written;
        SRV_INF(" - L2: [stream] no room in the state arena for %.3f MiB of a grouped write-through: %d tokens of sequence "
                "%d written from the sequence on the writer thread (record %.3f MiB, %zu of %zu row groups %.3f MiB, %zu "
                "checkpoint states %.3f MiB) in %.1f ms\n",
                (job->bytes + job->bytes_groups_written + job->bytes_draft_written) / (1024.0 * 1024.0), job->s_n_snap,
                job->s_seq, job->bytes / (1024.0 * 1024.0), (size_t) (job->n_groups_new + job->n_draft_new),
                job->groups.size() + job->draft_groups.size(),
                (job->bytes_groups_written + job->bytes_draft_written) / (1024.0 * 1024.0), job->n_ckpt_new,
                job->bytes_ckpt_written / (1024.0 * 1024.0), (ggml_time_us() - job->t_start) / 1000.0);
        wt_stream_landing l;
        l.seq          = job->s_seq;
        l.tokens       = job->s_tokens.clone();
        l.groups       = job->groups;
        l.draft_groups = job->draft_groups;
        l.record       = !job->groups_only;
        l.n_snap       = job->s_n_snap;
        l.ckpt_depth   = job->s_ckpt_depth;
        wt_stream_landed.push_back(std::move(l));
    }
    // a write-through job's staged bytes die with the job, whatever its result: this is where the permit is
    // given back, on the server thread, so the charge and the release are in one place
    for (const auto & job : done) {
        if (job->through && !job->streamed) {
            // the checkpoint states were staged too, so they are given back too - and so were the row groups
            // of a grouped snapshot, whose payload sat in RAM until the writer thread ran
            wt_staged_bytes -= std::min(wt_staged_bytes,
                                         job->bytes + job->ckpt.size() + job->bytes_groups + job->bytes_ckpt + job->bytes_drft_tail);
        }
    }
    // writes whose entry went while they were running. their files go after the batch: the file is named by its
    // tokens, so the entry that replaced this one may be landing in this very batch, behind the orphan
    std::vector<std::string> orphans;
    // and the groups a vanished job wrote with it: nobody names them and none will, and a group the store has never
    // been told is lived is not punchable - reclaim() passes it by, so its bytes stay charged to the disk budget
    // until a restart walks the journals and calls them dead by itself
    std::vector<cache_group_id> dead_rows;
    std::vector<cache_group_id> dead_ckpt;

    for (auto & job : done) {
        if (job->ckpt_only) {
            // [ckpt-tier] one checkpoint state's write: the checkpoint gives its arena slab back, and the store entry
            // stays pinned for as long as the checkpoint lives (the enqueue pin is kept, not dropped below)
            {
                const uint64_t cur = ckpt_tier_pending_bytes.load();
                ckpt_tier_pending_bytes = cur > job->tier_n ? cur - job->tier_n : 0;
            }
            auto cp = job->tier_ckpt;
            common_prompt_checkpoint * c = cp ? const_cast<common_prompt_checkpoint *>(cp.get()) : nullptr;
            if (job->status == 1) {
                if (c != nullptr) {
                    c->tier_set(job->tier_id.hash_hi, job->tier_id.hash_lo, job->tier_n);
                    // a tier copy is a group of its own: the disk budget gets its bytes back once the checkpoint that
                    // pins it lets go, rather than keeping them until a restart
                    packs_ckpt->mark_lived({ job->tier_id });
                    // a second pin for the same entry would never be given back: the set holds one per checkpoint
                    if (!ckpt_tier_pins.insert(job->tier_id).second && packs_ckpt) {
                        packs_ckpt->unpin({ job->tier_id });
                    }
                    job->ckpt_named.clear();   // the pin is ours now: the landing loop must not give it back
                    n_ckpt_tiered++;
                    bytes_ckpt_tiered += job->tier_n;
                    SRV_INF(" - L2: [ckpt-tier] the checkpoint state at %d tokens (%.3f MiB) is in the checkpoint store: its "
                            "arena slab is given back\n", (int) c->n_tokens, job->tier_n / (1024.0 * 1024.0));
                } else if (packs_ckpt) {
                    packs_ckpt->unpin({ job->tier_id });
                    job->ckpt_named.clear();
                }
            } else {
                if (c != nullptr) {
                    c->tier_pending  = false;
                    c->tier_retry_ms = ggml_time_ms() + 1000;
                }
                n_ckpt_tier_fail++;
                SRV_WRN(" - L2: [ckpt-tier] the checkpoint state at %d tokens did not land (%s): it stays in the arena\n",
                        c != nullptr ? (int) c->n_tokens : 0, job->err.c_str());
            }
            continue;
        }
        if (job->groups_only) {
            // a chunk has no entry to update: it only moved rows into the store. one that did not land leaves its
            // seat's list naming rows that are not there, so the seat is told to drop the list
            if (job->status != 1) {
                mark_wt_chunk_failure(job->seq);
                fwd_failed(*job);
            }

            SRV_INF(" - L2:   + %zu of %zu chunk row group(s), %.3f MiB written, %.3f MiB still staged (%s)\n",
                    job->n_groups_new, job->groups.size(), job->bytes_groups_written / (1024.0 * 1024.0),
                    wt_staged_bytes / (1024.0 * 1024.0), packs ? packs->summary().c_str() : "no store");
            continue;
        }

        auto it = states.begin();
        for (; it != states.end(); ++it) {
            if (it->uid == job->uid) {
                break;
            }
        }
        if (it == states.end()) {
            // the entry went while its write was in flight: true of a chunk job, which names none, and of a write
            // whose entry a caller let go of before the hold existed. The file has no index entry any more
            GGML_ASSERT(!job->holds_entry && "a write job's entry cannot leave the list while the job holds it");
            orphans.push_back(job->path);
            dead_rows.insert(dead_rows.end(), job->wrote.begin(), job->wrote.end());
            dead_ckpt.insert(dead_ckpt.end(), job->wrote_ckpt.begin(), job->wrote_ckpt.end());
            continue;
        }
        auto & state = *it;
        state.writing = false;
        // the hold goes when the result is applied, so an erase() this pass met with a hold is swept by the
        // sweep_dropped() at the end of this same poll
        const auto let_go = [&job, &state]() {
            if (job->holds_entry) {
                entry_release(state);
                job->holds_entry = false;
            }
        };
        if (job->status != 1) {
            if (!job->forward.empty() && job->seq >= 0) {
                // [shard] the owner refused or could not be reached: the seat's list names the owner's groups,
                // so it starts over and the next pass sends what the owner lacks
                mark_wt_chunk_failure(job->seq);
            }
            // [shard] a forwarded write-through record whose owner did not take it is written here instead: the
            // entry, the staged bytes and the seat's ownership all stay, so the id remains answerable
            const std::string rdir = peer_fallback && job->through && !job->forward.empty() && !job->groups_only &&
                                             !job->streamed && !job->plan && !job->split_tgt ? record_dir() : std::string();
            if (!rdir.empty()) {
                if (job->seq >= 0 && std::find(fwd_refused_seqs.begin(), fwd_refused_seqs.end(), job->seq) ==
                                             fwd_refused_seqs.end()) {
                    fwd_refused_seqs.push_back(job->seq);
                }
                const std::string owner = job->forward;
                const std::string local_path = rdir + "/" + std::filesystem::path(job->path).filename().string();
                const size_t kept = job->bytes + job->ckpt.size() + job->bytes_groups + job->bytes_ckpt + job->bytes_drft_tail;
                auto nj = std::make_shared<l2_write_job>();
                nj->uid              = job->uid;
                nj->holds_entry      = job->holds_entry;
                job->holds_entry     = false;
                nj->path             = local_path;
                nj->header           = std::move(job->header);
                nj->main             = std::move(job->main);
                nj->drft             = std::move(job->drft);
                nj->ckpt             = std::move(job->ckpt);
                nj->n_ckpt_states    = job->n_ckpt_states;
                nj->ckpt_meta        = std::move(job->ckpt_meta);
                nj->ckpt_sizes       = std::move(job->ckpt_sizes);
                nj->ckpt_named       = std::move(job->ckpt_named);
                nj->new_ckpt_states  = std::move(job->new_ckpt_states);
                nj->bytes_ckpt       = job->bytes_ckpt;
                nj->n_ckpt_new       = job->n_ckpt_new;
                nj->bytes_ckpt_written = job->bytes_ckpt_written;
                nj->bytes            = job->bytes;
                nj->release_ram      = job->release_ram;
                nj->through          = true;
                nj->n_tokens         = job->n_tokens;
                nj->trigger          = job->trigger;
                nj->bytes_meta       = job->bytes_meta;
                nj->batch            = job->batch;
                nj->version          = job->version;
                nj->seq              = -1;
                nj->t_start          = ggml_time_us();
                nj->groups           = std::move(job->groups);
                nj->new_groups       = std::move(job->new_groups);
                nj->tail             = std::move(job->tail);
                nj->has_tail         = job->has_tail;
                nj->draft_groups     = std::move(job->draft_groups);
                nj->drft_tail        = std::move(job->drft_tail);
                nj->bytes_drft_tail  = job->bytes_drft_tail;
                nj->n_draft_new      = job->n_draft_new;
                nj->bytes_draft_written = job->bytes_draft_written;
                nj->bytes_groups     = job->bytes_groups;
                nj->n_groups_new     = job->n_groups_new;
                nj->bytes_groups_written = job->bytes_groups_written;
                nj->wrote            = std::move(job->wrote);
                nj->wrote_ckpt       = std::move(job->wrote_ckpt);
                nj->release          = std::move(job->release);
                nj->tip_adoptable    = job->tip_adoptable;
                nj->local_fallback   = true;

                state.writing   = true;
                state.from_peer = false;
                note_owner_now(state.prompt.tokens, owner);
                state.prompt.owner.clear();
                wt_staged_bytes += kept;
                SRV_WRN(" - L2: the owner %s did not take %d tokens (%s): writing the write-through record here at %s, "
                        "this box owns them now\n", owner.c_str(), job->n_tokens, job->err.c_str(), local_path.c_str());
                l2_enqueue(std::move(nj));
                continue;
            }
            if (!job->forward.empty() && job->seq < 0 && !job->through && peer_fallback) {
                // [shard] an entry whose owner did not take it: it is written here once this pass is over
                SRV_WRN(" - L2: the owner %s did not take %d tokens (%s): writing them here, this box owns them now\n",
                        job->forward.c_str(), job->n_tokens, job->err.c_str());
                note_owner_now(state.prompt.tokens, job->forward);
                state.prompt.owner.clear();
                state.from_peer = false;
                fwd_fallback_uids.push_back(state.uid);
            }
            fwd_failed(*job);
            if (job->through) {
                // the entry holds nothing but the tokens that name the file, and the seat still owns the KV:
                // the next boundary's snapshot covers these rows again
                SRV_WRN(" - L2: %s for the write-through file %s, the seat keeps its state\n", job->err.c_str(), job->path.c_str());
                let_go();
                erase(it);
                continue;
            }
            SRV_WRN(" - L2: %s for %s, the entry stays in RAM\n", job->err.c_str(), job->path.c_str());
            state.write_release = false; // the entry never gave its buffers up: the shared view was all there was
            let_go();
            continue;
        }
        if (!job->forward.empty() && job->seq >= 0) {
            fwd_conflicts.erase(job->seq);
        }
        if (!job->forward.empty()) {
            // [shard] the owner holds it now: the entry is a view of the owner's record, as a peer listing would
            // have made it, and nothing of it is this box's to reference, budget or punch
            state.spill_path        = job->path;
            state.spill_bytes       = job->bytes + job->ckpt.size();
            state.spilled_tail      = job->has_tail;
            state.spilled_drft_tail = job->bytes_drft_tail > 0;
            state.from_peer         = true;
            state.resident          = false;
            state.data.main         = common_state_buf();
            state.data.drft         = common_state_buf();
            state.groups            = job->groups;
            state.draft_groups      = job->draft_groups;
            l2_set_spilled_ckpts(state, job->ckpt_meta, job->ckpt_sizes, job->ckpt_named);
            state.write_release = false;
            // [index-view] the owner's record is the state now: the entry is a view of it, as a peer's is
            l2_state_view(state);
            let_go();
            continue;
        }
        state.spill_path  = job->path;
        log_sessions(state, '+', state.sessions);
        state.prompt.t_unsaved_ms = 0; // [ram-first] the disk holds this entry whole now
        state.tip_adoptable = state.tip_adoptable || job->tip_adoptable;
        state.spill_bytes = job->bytes + job->ckpt.size(); // the file's whole payload
        state.spilled_tail = job->has_tail;                // v6: one more block behind the checkpoints
        state.spilled_drft_tail = job->bytes_drft_tail > 0;   // v9: the draft's own tail block
        // the resume points this file holds, off the header it was written with: an entry whose RAM copy of them is
        // shed reads them back out of the record, and a live one is shaped like the scan's
        l2_set_spilled_ckpts(state, job->ckpt_meta, job->ckpt_sizes, job->ckpt_named);
        if (job->through) {
            // the entry never held these bytes: the file is its only copy, so it is a disk-only index entry
            state.resident = false;
        } else if (state.write_release) {
            // the file is the copy now: the entry gives its view back and the mapping returns to
            // common_state_buf's pool
            state.data.main = common_state_buf();
            state.data.drft = common_state_buf();
            state.resident  = false;
        }
        // else a mirror: the entry kept its buffers through the write, which is the point of a mirror
        const double t_ms = (ggml_time_us() - job->t_start) / 1000.0;
        const size_t written = job->bytes + job->ckpt.size();
        // what the record is made of, section by section: the sum is the payload, and seeing the parts is how a
        // reader tells a conversation's rows from the state every pass rewrites
        SRV_INF(" - L2: %s %7d tokens (%.3f MiB: main %.1f, draft %.1f, checkpoints %.1f in %zu, tail %.1f) in %.0f ms (%.2f GB/s) to %s\n",
                job->through ? "wrote through" : state.write_release ? "spilled" : "mirrored",
                job->n_tokens, written / (1024.0 * 1024.0),
                job->n_main() / (1024.0 * 1024.0), job->n_drft() / (1024.0 * 1024.0),
                job->ckpt.size() / (1024.0 * 1024.0), job->n_ckpt_states, job->n_tail() / (1024.0 * 1024.0),
                t_ms, (written / 1e9) / (t_ms / 1000.0), job->path.c_str());

        // [l2-wear] what this record's bytes are, by kind and by what made the write happen. Its payload sections
        // land with the record and are counted here; its ROWS are counted where they reached the packs, which is
        // the only place a pass whose record never landed at all can be counted
        {
            const int trig = job->trigger;
            l2_wear_batch = job->batch;
            wear_add(L2_WEAR_HEADER,      trig, job->header.size() + job->bytes_meta);
            wear_add(L2_WEAR_MAIN,        trig, job->n_main());
            wear_add(L2_WEAR_DRAFT,       trig, job->n_drft() + job->n_drft_tail());
            wear_add(L2_WEAR_TAIL,        trig, job->n_tail());
            wear_add(L2_WEAR_CHECKPOINTS, trig, job->ckpt.size());
            l2_wear_batch = false;
            wear_records++;
        }

        // a grouped snapshot's rows are not in that file, so they get their own line: how many
        // groups the store had never seen, and how many bytes they are. a run where this reads "+ 0 groups"
        // every time is the shared-prefix case doing its job
        if (!job->groups.empty() || !job->draft_groups.empty()) {
            // the entry now names these groups, and the store counts them as held: a group is alive for as long
            // as a record names it, and this is where a record starts naming one
            const size_t missing = set_entry_groups(state, job->groups, job->draft_groups);

            // a row the store does not hold is a row this record cannot install. It stays on the disk - the rows
            // it does name are real - but it is no longer a match, and it releases nothing
            state.broken = missing > 0;

            SRV_INF(" - L2:   + %zu of %zu row groups new, %.3f MiB written (%s)\n",
                    job->n_groups_new, job->groups.size(), job->bytes_groups_written / (1024.0 * 1024.0),
                    packs ? packs->summary().c_str() : "no store");
            if (!job->draft_groups.empty()) {
                SRV_INF(" - L2:   + %zu of %zu draft row groups new, %.3f MiB written\n",
                        job->n_draft_new, job->draft_groups.size(), job->bytes_draft_written / (1024.0 * 1024.0));
            }
        }

        // a v8 record names its checkpoint states instead of carrying them: the ones the store had never seen
        // were written once here, and every later record of the conversation names them for nothing
        if (packs_ckpt && !job->ckpt_named.empty()) {
            std::vector<cache_group_id> named;
            for (const auto & id : job->ckpt_named) {
                if (id.hash_hi != 0 || id.hash_lo != 0) {
                    named.push_back(id);
                }
            }
            if (!named.empty()) {
                set_entry_ckpt_groups(state, std::move(named));

                SRV_INF(" - L2:   + %zu checkpoint state(s) named, %zu new, %.3f MiB written (%s)\n",
                        state.ckpt_groups.size(), job->n_ckpt_new, job->bytes_ckpt_written / (1024.0 * 1024.0),
                        packs_ckpt->summary().c_str());
            }
        }
        state.write_release = false;
        let_go();
    }

    for (const auto & path : orphans) {
        bool held = false;
        for (const auto & state : states) {
            if (state.spill_path == path) {
                held = true;
                break;
            }
        }
        SRV_INF(" - L2: dropping the orphaned file, its entry went%s: %s\n",
                held ? " (kept: another entry names it)" : "", path.c_str());
        if (!held) {
            unlink_own(path, "an orphaned file");
        }
    }

    // the pins the submits took are let go last, once every entry of this batch has taken its own references (or
    // the job failed and no entry will): a group whose pin was dropped without a record naming it is dead now, and
    // the next punch is what the budget asked for
    for (const auto & job : done) {
        if (packs) {
            packs->unpin(job->groups);
            packs->unpin(job->draft_groups);
        }
        if (packs_ckpt) {
            packs_ckpt->unpin(job->ckpt_named);
        }

        if (job->status != 1) {
            // the job failed with some of its rows already in the packs: no record names them, and none will - the
            // seat's list is told to start over. They are dead, not mid-write, and their bytes were written by this
            // run: without this they sat in the index at zero references, charged to the budget, punchable by
            // nothing until a restart walked the journals and called them dead by itself.
            // Only the ids this job WROTE: a group it deduped belongs to another record that may be landing right
            // now, and marking that one dead would hand its rows to the next punch
            if (packs) {
                packs->orphan(job->wrote);
            }
            if (packs_ckpt) {
                packs_ckpt->orphan(job->wrote_ckpt);
            }
        }
    }

    // the writes whose entry went, whatever their result: their pins were given back above, so from here their own
    // groups sit at zero references - and a group the store has never been told is lived is not punchable, because
    // reclaim() passes it by. Without this a write that landed after its entry went left its bytes charged to the
    // disk budget and unreclaimable until a restart walked the journals and called them dead by itself
    if (packs && !dead_rows.empty()) {
        packs->orphan(dead_rows);
    }
    if (packs_ckpt && !dead_ckpt.empty()) {
        packs_ckpt->orphan(dead_ckpt);
    }

    // an entry an erase() met a caller inside of is dropped here, at the end of the pass that wanted it gone: the
    // holder is out of it by the time the next pass runs, and every other drop in this pass took effect already
    sweep_dropped();

    // the longer snapshot of a conversation supersedes the shorter ones, and this is where they go - after the
    // whole batch, because the record can have landed over a chunk that failed in this same pass: releasing first
    // would leave the conversation with the copies that do not read and throw away the ones that do
    for (const auto & job : done) {
        if (job->groups_only || job->status != 1) {
            continue;
        }

        auto it = states.begin();
        for (; it != states.end(); ++it) {
            if (it->uid == job->uid) {
                break;
            }
        }
        if (it == states.end() || !it->spilled()) {
            continue;
        }

        // asked again now that this batch's failures have orphaned their groups: the landing above refs a group
        // a failed chunk wrote and this pass marked dead a moment later
        if (packs != nullptr && !it->broken && !it->groups.empty() && !it->from_peer) {
            std::vector<cache_group_id> pinned;
            size_t missing = packs->pin_missing(it->groups, pinned) + packs->pin_missing(it->draft_groups, pinned);
            packs->unpin(pinned);
            if (missing > 0) {
                SRV_WRN(" - L2: %s names %zu row group(s) the store no longer holds - it supersedes nothing\n",
                        it->spill_path.c_str(), missing);
                it->broken = true;
            }
        }

        if (!it->broken) {
            release_superseded(*it);
        }

        if (it->preamble) {
            save_preamble_list();
        }
    }

    // [index-view] the records that landed in this pass are settled - release_superseded compared their tokens - so
    // an entry on disk, mirrored or not, keeps the hashes a match needs and not the token list
    bool to_view = false;
    for (auto & st : states) {
        if (!st.from_peer && st.spilled() && !st.writing && !st.dropped && !st.loading && !st.preamble &&
                !st.prompt.tokens.empty() && st.prompt.delta_pins.empty() &&
                (!st.prompt.delta || st.prompt.delta->get())) {
            l2_settle_view(st, has_mtmd);
            to_view = true;
        }
    }
    if (to_view) {
        trim_own_index();
    }
    trim_index_entries();

    for (const auto & r : releasing) {
        const auto res = release_session(r.first, r.second);
        if (res.ram_entries + res.disk_records > 0) {
            SRV_INF(" - L2: session %s: %d RAM entr%s and %d record(s) that landed after its release are dropped\n",
                    r.first.c_str(), res.ram_entries, res.ram_entries == 1 ? "y" : "ies", res.disk_records);
        }
    }
}

// [session-release] every reader of this entry is a session the release poll is about to drop: a record that
// landed for a session already being released is not a restore candidate in the pass before that drop
bool server_prompt_cache::entry_releasing(const server_prompt_cache_state & st) const {
    if (releasing.empty() || st.sessions.empty()) {
        return false;
    }

    for (const auto & s : st.sessions) {
        bool found = false;
        for (const auto & r : releasing) {
            if (r.first == s) {
                found = true;
                break;
            }
        }
        if (!found) {
            return false;   // an unnamed reader, or one that is not being released, still names this record
        }
    }

    return true;
}

std::string server_prompt_cache::preamble_list_path() const {
    return disk_dir.empty() ? std::string() : disk_dir + "/preamble-" + model_key + ".list";
}

void server_prompt_cache::save_preamble_list() const {
    const std::string path = preamble_list_path();
    if (path.empty()) {
        return;
    }

    std::string body;
    for (const auto & st : states) {
        if (st.preamble && !st.from_peer && !st.spill_path.empty()) {
            body += std::filesystem::path(st.spill_path).filename().string() + "\n";
        }
    }

    // written whole, synced and renamed over the old one, so a crash leaves one list or the other
    std::string err;
    if (!l2_write_durable(path, /*direct*/ false, err, [&](std::ostream & f) {
            return (bool) f.write(body.data(), (std::streamsize) body.size());
        })) {
        SRV_WRN(" - L2: could not write %s: %s\n", path.c_str(), err.c_str());
    }
}

void server_prompt_cache::load_preamble_list() {
    const std::string path = preamble_list_path();
    if (path.empty()) {
        return;
    }

    std::ifstream f(path);
    // [dir-caps] disk_dir moved off a read-only directory: the list it had is read from there, once
    const bool legacy = !f && !meta_legacy_dir.empty();
    if (legacy) {
        f.open(meta_legacy_dir + "/preamble-" + model_key + ".list");
    }
    std::set<std::string> names;
    for (std::string line; std::getline(f, line);) {
        if (!line.empty()) {
            names.insert(line);
        }
    }

    int n = 0;
    for (auto & st : states) {
        if (!st.from_peer && !st.spill_path.empty()
                && names.count(std::filesystem::path(st.spill_path).filename().string()) > 0) {
            st.preamble = true;
            n++;
        }
    }

    if (n > 0) {
        SRV_INF(" - L2: %d preamble entr%s from %s\n", n, n == 1 ? "y" : "ies",
                legacy ? meta_legacy_dir.c_str() : path.c_str());
        if (legacy) {
            save_preamble_list();
        }
    }
}

bool server_prompt_cache::wait_write(server_prompt_cache_state & state) {
    // an entry with no uid has no job of its own: spill() names the entry before it submits, so there is nothing
    // in flight to wait for and nothing to find the entry by afterwards
    if (state.uid == 0) {
        return !state.writing;
    }

    // by uid, not by the reference: the poll this runs applies every finished job of the pass, and one of them
    // can be a newer record of the same conversation whose release_superseded drops this entry. After each poll
    // the entry is found again, and one that is not there is reported gone rather than read
    const uint64_t uid = state.uid;

    for (;;) {
        if (!state.writing) {
            return true;
        }
        {
            std::unique_lock<std::mutex> lk(l2_mtx);
            l2_cv.wait(lk, [&] { return !l2_done.empty() || (l2_queue.empty() && l2_in_flight == 0); });
        }
        poll_writes();

        const bool alive = std::any_of(states.begin(), states.end(),
                [uid](const server_prompt_cache_state & st) { return st.uid == uid; });
        if (!alive) {
            return false;
        }
    }
}

// an erase() that met a caller inside the entry marks it instead of dropping it: nothing else may take it for a
// restore, and nothing may free it until the caller is out. This is where they go - at the end of a poll, and
// before the pickers run in update(), both of which are on the loop thread the callers themselves run on
void server_prompt_cache::sweep_dropped() {
    for (auto it = states.begin(); it != states.end(); ) {
        if (it->dropped && !it->loading) {
            it = erase(it);
        } else {
            ++it;
        }
    }
}

bool server_prompt_cache::writes_in_flight() const {
    std::lock_guard<std::mutex> lk(l2_mtx);
    return !l2_queue.empty() || l2_in_flight > 0 || !l2_done.empty();
}

// [shutdown-bound] what the stop leaves behind when the drain runs out of time: one entry per job with what it was
// writing, so the log names the record a restart will not find
std::string server_prompt_cache::writes_in_flight_report() const {
    std::lock_guard<std::mutex> lk(l2_mtx);
    const auto one = [](const l2_write_job & j) {
        const char * kind = j.ckpt_only ? "checkpoint" : j.groups_only ? "rows" : j.through ? "write-through" : "record";
        const size_t held = j.bytes + j.bytes_groups + j.bytes_ckpt + j.bytes_drft_tail + j.ckpt.size();
        return string_format("%s seq %d %.1f MiB %d tokens%s%s", kind, j.seq, held / 1048576.0, j.n_tokens,
                             j.forward.empty() ? "" : " forwarded to ", j.forward.c_str());
    };
    std::string out = string_format("%zu in flight, %zu queued, %zu waiting to be applied", l2_in_flight,
                                    l2_queue.size(), l2_done.size());
    if (l2_current) {
        out += "; writing " + one(*l2_current);
    }
    for (const auto & job : l2_queue) {
        out += "; queued " + one(*job);
    }
    return out;
}

bool server_prompt_cache::wait_writes(int64_t deadline_us) {
    const int64_t t0 = ggml_time_us();
    for (;;) {
        bool idle = false;
        {
            std::unique_lock<std::mutex> lk(l2_mtx);
            const auto done = [&] { return !l2_done.empty() || (l2_queue.empty() && l2_in_flight == 0); };
            if (deadline_us == 0) {
                l2_cv.wait(lk, done);
            } else {
                const int64_t left = deadline_us - ggml_time_us();
                if (left <= 0 || !l2_cv.wait_for(lk, std::chrono::microseconds(left), done)) {
                    lk.unlock();
                    // [shutdown-bound] a write that does not land in the stop's time is abandoned, and named
                    const std::string report = writes_in_flight_report();
                    SRV_WRN("shutdown: abandoning the write drain after %.1f s: %s\n", (ggml_time_us() - t0) / 1e6,
                            report.c_str());
                    server_shutdown_set_writes(report);
                    return false;
                }
            }
            idle = l2_queue.empty() && l2_in_flight == 0;
        }
        poll_writes();
        if (idle) {
            std::lock_guard<std::mutex> lk(l2_mtx);
            if (l2_queue.empty() && l2_in_flight == 0 && l2_done.empty()) {
                return true;
            }
        }
    }
}

size_t server_prompt_cache::pending_release_bytes() const {
    size_t res = l2_ckpt_inflight_bytes.load();
    for (const auto & state : states) {
        if (state.writing && state.write_release && !state.from_peer) {
            // the bulk that goes when the file lands, as the slab it maps: the checkpoints stay
            res += state.data.main.capacity() + state.data.drft.capacity();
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

// [near-superseded] a longer record that covers at least `pct` per cent of an older one's own tokens makes the older
// one a stale depth: a restore of its prompt resumes from the shared prefix and prefills only its tail. The arithmetic
// is integer on purpose - 95% of 260,000 tokens decides a file's fate, and a float at the boundary does not
static bool l2_near_superseded(size_t lcp, size_t n_older, int pct, int min_tokens) {
    if (pct <= 0 || n_older == 0 || lcp >= n_older) {
        return false; // off, or the whole record is covered and that is the exact-prefix rule's business
    }

    if ((int64_t) lcp < (int64_t) min_tokens) {
        return false;
    }

    return (int64_t) lcp * 100 >= (int64_t) pct * (int64_t) n_older;
}

bool server_prompt_cache::near_superseded(size_t lcp, size_t n_older) const {
    return l2_near_superseded(lcp, n_older, near_superseded_pct, near_superseded_min_tokens);
}

// [near-superseded] the tokens of a trail that a shared prefix of `n` tokens covers. A state or a window that starts
// at or past the divergence is the dead record's own continuation, and holding it for the successor keeps bytes
// nothing will read
static std::vector<cache_group_id> l2_trail_within(const std::vector<cache_group_id> & ids, size_t n) {
    std::vector<cache_group_id> out;

    for (const auto & g : ids) {
        if (g.key.pos_lo >= 0 && (size_t) (g.key.pos_lo + g.key.n_window) <= n) {
            out.push_back(g);
        }
    }

    return out;
}

void server_prompt_cache::release_superseded(server_prompt_cache_state & state) {
    // strictly shorter, never the same length: an entry with the same tokens names the same file, so releasing it
    // here would unlink the file the entry that just landed points at - the write-through entry of a conversation
    // and the one its shutdown spill makes for the same tokens do occur, and the survivor would lose that path
    for (auto it = states.begin(); it != states.end();) {
        if (&*it == &state || it->resident || !it->spilled() || it->writing || it->from_peer || it->preamble ||
                entry_held_by_sequence(it->uid) || !it->prompt.delta_pins.empty() ||
                it->n_tokens_indexed() >= (int) state.prompt.tokens.size()) {
            ++it;
            continue;
        }
        // [delta] a record whose delta id a forwarded successor does not carry stays when that successor names no id it
        // continued: its writer may be a build without that field (a rollout). Dropping it makes the id unknown
        if (it->prompt.delta && it->prompt.delta->get()) {
            const std::string & old_id = it->prompt.delta->get()->id;
            const auto succ = state.prompt.delta ? state.prompt.delta->get() : nullptr;
            const auto spar = state.prompt.delta ? state.prompt.delta->parent() : nullptr;
            const bool carried = (succ && succ->id == old_id) || (spar && spar->id == old_id);
            if (state.ingested && !carried && !spar) {
                ++it;
                continue;
            }
        }
        const size_t n_old = it->n_tokens_indexed();
        const int len = n_old == 0 ? 0 : entry_lcp(*it, state.prompt.tokens);
        const bool exact = (size_t) len == n_old;
        // [near-superseded] and the shape a client that re-tokenizes its own reply leaves behind: shared all the way
        // to within a few tokens of the older record's tip. The whole prompt is compared, images included
        const bool near = !exact && near_superseded((size_t) len, n_old);

        if (!exact && !near) {
            ++it;
            continue;
        }

        SRV_INF(" - L2: releasing a %ssuperseded snapshot of %d tokens (%.3f MiB) under the new %d-token one%s\n",
                near ? "near-" : "", (int) n_old, it->spill_bytes / (1024.0 * 1024.0),
                (int) state.prompt.tokens.size(), near ? " - its tail past the shared prefix is all it held" : "");

        // the states it named are this conversation's, not the dead file's: hold them for the successor before the
        // erase gives the references back, so the next record names those depths instead of writing them again. A
        // near prefix covers only what it reaches: past the divergence the trail is the dead record's own tail, and
        // a hold there keeps bytes nothing will read
        const size_t cover = (size_t) len;

        if (exact) {
            hold_ckpt_trail(state, it->ckpt_groups);
            hold_ckpt_trail(state, it->ckpt_trail);
            hold_row_trail(state, it->groups);
            hold_row_trail(state, it->draft_groups);
        } else {
            hold_ckpt_trail(state, l2_trail_within(it->ckpt_groups, cover));
            hold_ckpt_trail(state, l2_trail_within(it->ckpt_trail, cover));
            hold_row_trail(state, l2_trail_within(it->groups, cover));
            hold_row_trail(state, l2_trail_within(it->draft_groups, cover));
        }

        // [session-release] the successor holds these conversations now
        entry_add_sessions(state, it->sessions);

        it = erase(it);
    }
}

server_prompt_cache::l2_read_result server_prompt_cache::unspill(server_prompt_cache_state & state, int want_depth) {
    l2_sink sink;
    sink.main      = &state.data.main;
    sink.drft      = &state.data.drft;
    sink.tail      = &state.data.tail;
    sink.drft_tail = &state.drft_tail;
    sink.ckpts     = &state.prompt.checkpoints;
    sink.pinned    = &state.prompt.pinned_n_tokens;
    sink.entry_prompt = true;
    return unspill_into(state, sink, want_depth);
}

server_prompt_cache::l2_read_result server_prompt_cache::unspill_into(server_prompt_cache_state & state, l2_sink & sink,
                                                                      int want_depth) {
    bool corrupt = false;

    // this reference lives across poll_writes(), which applies writes and lets a newer record release what it
    // supersedes. Held for as long as the caller holds it: erase() and the LRU pickers leave it alone, or a restore
    // would go on installing from a freed entry. A sliced install's own hold is counted beside this one
    entry_hold_guard guard(state);

    // a spill in flight has not taken the entry's bytes: the job holds a shared view of the same buffer, so the
    // conversation is still readable from RAM and the load need not wait for the file
    if (state.resident && state.size() > 0) {
        return L2_READ_OK;
    }

    if (state.writing) {
        // the bytes are in the writer's hands, not the entry's: let the file land. That poll can drop this entry
        // (a newer record releasing what it supersedes), and then there is nothing left to read - a miss, and the
        // caller prefills rather than installing from an entry that is gone
        if (!wait_write(state)) {
            return L2_READ_TRANSIENT;
        }
    }
    if (state.resident) {
        return L2_READ_OK; // already in RAM, resident or mirrored
    }

    // test hook, the transient failure the tri-state exists for: LLAMA_SERVER_L2_READ_FAIL_ONCE=1 fails the first
    // read of the process the way an allocation or an io error would, so a test can prove the caller installs
    // nothing instead of half a payload
    {
        static std::atomic<int> fail_once{std::getenv("LLAMA_SERVER_L2_READ_FAIL_ONCE") != nullptr ? 1 : 0};
        if (fail_once.exchange(0) == 1) {
            SRV_WRN(" - L2: failing the read of %s as transient (test hook)\n", state.spill_path.c_str());
            return L2_READ_TRANSIENT;
        }
    }

    // the list the read is about to grow: a transient failure has to leave the entry as the stub it was, and a
    // checkpoint with bytes but no payload behind them is worse than no checkpoint (load_tgt() answers true for it)
    const auto ckpts_before = state.prompt.checkpoints;

    bool       ok     = false;
    const int64_t t_read = ggml_time_us();

    try {
        auto meta = l2_record_meta::of(state);
        meta.want_depth = want_depth;
        meta.ladder_cut = ladder_cut_next >= 0 && ladder_cut_next == want_depth;
        ladder_cut_next = -1;
        ok = unspill_meta(meta, sink, /*yield_units*/ true, &corrupt);
    } catch (const std::exception & err) {
        // the read runs on the server thread here: a header that lies reaches the allocator, and one bad file
        // must cost a miss, not the process
        SRV_WRN(" - L2: reading %s: %s\n", state.spill_path.c_str(), err.what());
        corrupt = true;
    }

    state.read_ms = (ggml_time_us() - t_read) / 1000; // what the restore's phase line prices

    // [spill-cost] a whole-state restore is a read-rate sample: every byte of the state came out of the file. A
    // grouped record's file is only its partial (install_groups() samples that restore as a whole instead)
    if (ok && state.groups.empty()) {
        spill_cost_saw_read(bytes_to_restore(state), (double) state.read_ms);
    }

    if (!ok) {
        // whatever the read managed to write before it failed goes: the entry is a stub again and the caller
        // installs nothing. Corrupt is the only answer that lets its file go
        state.data         = server_prompt_data();
        state.drft_tail    = common_state_buf();
        state.prompt.checkpoints = ckpts_before;
        return corrupt ? L2_READ_CORRUPT : L2_READ_TRANSIENT;
    }

    // [l2-wear] the record was read for this entry: its bytes bought a restore, which is what the counter of the
    // records nobody read is the complement of
    state.read_by_restore = true;

    // for a grouped record, what follows the header is the state a span cannot carry and not the KV. Marked
    // before anything else can look at the entry: from here a write of it as a v4 whole state would put a
    // partial behind a header that promises the conversation, and the ladder drops and rewrites a stale mirror
    // without asking
    {
        // the file stays: the entry is now mirrored (in RAM and on disk), exactly as after a mirror. measured:
        // a 144,700-token conversation came back from disk, the file was unlinked, the conversation lived only
        // in its slot for four minutes, the server crashed, and its next turn found an 88k-token snapshot on
        // disk - the periodic mirror writes cache entries, never live slots. kept, the file is what a crash
        // falls back to; the budget reaps it when it is superseded (release_superseded) or old
        state.resident = true;
        if (!state.groups.empty()) {
            state.main_is_partial = true;
        }
    }
    return L2_READ_OK;
}

// [arena] a restore that finds no room in the state arena is a transient miss: the record stays, the seat waits
bool server_prompt_cache::unspill_meta(const l2_record_meta & meta, l2_sink & sink, bool yield_units, bool * corrupt) {
    l2_arena_refused_tl = false;
    l2_peer_down_tl     = false;

    // test hook: a write in flight holds the arena, as staged pieces do on a busy box. Never set in production
    static const bool arena_held_by_writes = std::getenv("LLAMA_SERVER_L2_READ_ARENA_HELD") != nullptr;
    if (arena_held_by_writes && writes_in_flight()) {
        SRV_WRN("%s", " - L2: no room in the state arena for this restore now: it waits (test hook)\n");
        l2_arena_refused_tl = true;
        if (corrupt != nullptr) {
            *corrupt = false;
        }
        return false;
    }

    try {
        return unspill_meta_inner(meta, sink, yield_units, corrupt);
    } catch (const common_state_buf_full & e) {
        SRV_WRN(" - L2: no room in the state arena for %.1f MiB of this restore now: it waits\n", e.need / (1024.0 * 1024.0));
        l2_arena_refused_tl = true;
        if (corrupt != nullptr) {
            *corrupt = false;
        }
        return false;
    }
}

bool server_prompt_cache::unspill_meta_inner(const l2_record_meta & meta, l2_sink & sink, bool yield_units, bool * corrupt) {
    // a record from a peer is read from the peers' packs: read-only, over every peer directory, and a group a
    // peer punched since the index was built simply fails its read below, which is a miss
    cache_pack_store * rows = packs.get();
    cache_pack_store * ckpt = packs_ckpt.get();

    if (meta.from_peer) {
        rows = peer_store(false);
        ckpt = peer_store(true);
    }

    if (!meta.groups.empty() && rows == nullptr) {
        // the rows this record names live in the packs, and reading the payload behind the header would install the
        // state a span cannot carry as if it were the whole conversation. With no store open - the flag off, the
        // directory would not open, or another model's cache - it is a miss and the caller prefills
        SRV_INF(" - L2: %d tokens are recorded as row groups and the pack store is not open - treating it as a miss\n",
                meta.n_tokens);
        return false;
    }

    const int64_t t_start = ggml_time_us();

    // [trim] a restore from a peer is a use of its record, and the owner's trim reads that from the file's mark
    if (meta.from_peer) {
        cache_vfs_note_use(meta.spill_path);
    }

    // [shard] a peer's record over the network reads through the same stream, straight into the sink's buffers
    const auto     fp = cache_vfs_istream(meta.spill_path);
    std::istream & f  = *fp;
    if (!f) {
        SRV_WRN(" - L2: cannot reopen %s\n", meta.spill_path.c_str());

        // a file that is not there cannot read back on any later attempt: the entry is dead, and classing it
        // transient keeps it winning the match - an eviction and a full prefill per request until the reaper takes it
        std::error_code ec;
        uint64_t        rsize  = 0;
        const bool      remote = cache_vfs_remote(meta.spill_path);
        const bool      gone   = remote ? !cache_vfs_stat(meta.spill_path, rsize)
                                        : !std::filesystem::exists(meta.spill_path, ec);
        if (gone && remote && cache_vfs_down(meta.spill_path)) {
            // [peer-wait] a peer that does not answer has not deleted anything: the entry waits for it
            SRV_WRN(" - L2: the peer of %s does not answer: the entry is kept for when it does\n", meta.spill_path.c_str());
            l2_peer_down_tl = true;
        } else if (corrupt != nullptr && gone) {
            SRV_WRN(" - L2: %s is gone: the entry is dead, not slow\n", meta.spill_path.c_str());
            *corrupt = true;
        }
        return false;
    }

    // the payload blocks come in direct where the filesystem gives it. Buffered, this read pays for the pages it
    // leaves in the cache as well as for the copy, and it measured ~1 GB/s against ~7 for one direct stream on the
    // same drive. The framing stays on the stream: it is a few hundred bytes and a block of its own
    l2_direct_read direct;
    {
        bool             gave_direct = false;
        const int        fd          = cache_open_read(meta.spill_path, gave_direct);
        std::error_code  ec;
        const uint64_t   size        = fd >= 0 ? std::filesystem::file_size(meta.spill_path, ec) : 0;

        if (fd >= 0 && gave_direct && !ec && direct.take_bounce()) {
            direct.fd       = fd;
            direct.bounce   = direct.borrowed;
            direct.bounce_n = CACHE_DIRECT_BUF_CAP;
            direct.size     = size;
        } else if (fd >= 0) {
            cache_close_read(fd);
        }
    }

    // what the read actually pulled off the disk, which is not what the record's own size says: a record that
    // names its checkpoint states reads them from the checkpoint store as well
    size_t bytes_read       = 0;
    size_t bytes_ckpt_store = 0;

    // the identifying header is already in RAM - skip straight to the bulk, except for a grouped entry, which
    // re-reads it: the file is named by its tokens, so a record of the same prompt written another way lands on the
    // same path, and installing groups behind a payload that was a whole state would put two cells at every position
    l2_spill_index_entry hdr_entry;
    uint32_t             version = 0;

    if (!l2_read_header(f, meta.spill_path, has_mtmd, meta.groups.empty() ? nullptr : &hdr_entry, &version, corrupt)) {
        return false;
    }

    // the manifest at the end of the file is what says the record was finished, and it is the only thing that names
    // the sections inside it. Behind a missing one the bytes are whatever a write managed to land, so an entry the
    // scan did not salvage is a miss and the caller prefills, as a torn file is everywhere else here
    std::vector<l2_section_ref> sections;
    const bool                  sectioned = version >= L2_SPILL_VERSION_SECTIONS;
    // a salvaged entry has no manifest to ask where its sections are. Each one carries its own length and checksum,
    // so the read walks them from the start of the payload and stops at the first that does not verify
    const bool                  walked    = sectioned && meta.salvaged;

    if (sectioned && !walked) {
        uint64_t record_bytes = 0;

        if (!l2_read_manifest(f, meta.spill_path, version, sections, record_bytes)) {
            if (corrupt) {
                *corrupt = true;   // the record's own shape is wrong: this file is not going to read
            }
            return false; // l2_read_manifest said which of its checks the record failed
        }

        // the version says how the payload is laid out at v7, not what is in it, so the tail comes from the manifest
        hdr_entry.has_tail = l2_find_section(sections, L2_SECTION_TAIL) != nullptr;
    }

    if (!meta.groups.empty()) {
        // a salvaged entry is a prefix of the record it was read from: the file still names the groups the cut
        // gave up, and it keeps a tail section this entry no longer has tokens for
        const bool groups_match = meta.salvaged
            ? meta.groups.size() <= hdr_entry.groups.size() &&
              std::equal(meta.groups.begin(), meta.groups.end(), hdr_entry.groups.begin())
            : hdr_entry.groups == meta.groups;

        if (!groups_match || hdr_entry.has_tail != meta.spilled_tail) {
            SRV_WRN(" - L2: %s no longer holds the %zu row groups this entry names - treating it as a miss\n",
                    meta.spill_path.c_str(), meta.groups.size());
            return false;
        }
    }

    // for a grouped record, what follows the header is the state a span cannot carry and not the KV. Marked before
    // anything else can look at the entry: from here a write of it as a v4 whole state would put a partial behind a
    // header that promises the conversation, and the ladder drops and rewrites a stale mirror without asking
    if (!meta.groups.empty()) {
        // main_is_partial is the entry's, set by unspill_into()
    }

    // the units the payload comes back in, and how each one is run: with the task queue
    // drained around it when the server wired a yield, inline otherwise (an entry read outside the server
    // loop still has to happen)
    size_t unit_bytes = restore_unit_mib > 0 ? 1024ull*1024ull*(size_t) restore_unit_mib : 0;

    // test hooks, the pair of LLAMA_SERVER_L2_WRITE_DELAY_MS: a small unit and a slow disk let a test watch
    // the queue being drained in the middle of a restore instead of after it
    if (const char * b = std::getenv("LLAMA_SERVER_RESTORE_UNIT_BYTES")) {
        unit_bytes = (size_t) std::strtoul(b, nullptr, 10);
    }
    const int delay_ms = std::getenv("LLAMA_SERVER_RESTORE_DELAY_MS")
        ? std::atoi(std::getenv("LLAMA_SERVER_RESTORE_DELAY_MS"))
        : 0;

    const auto run = [&](const std::function<void()> & work) {
        const auto read_unit = [&] {
            work();
            g_cache_read_units.fetch_add(1, std::memory_order_relaxed);
            if (delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
        };

        if (yield_units && restore_yield) {
            restore_yield(read_unit);
        } else {
            read_unit();
        }
    };

    // one payload block. For a v7 record the manifest names its offset, its length and the checksum its bytes have
    // to match, and a block the manifest does not name is not in the file; for a v4-v6 record the blocks follow one
    // another and only their length prefixes say where one ends
    const auto block = [&](uint32_t id, const char * name, auto & v) {
        const l2_section_ref * sec = nullptr;

        if (sectioned && !walked) {
            sec = l2_find_section(sections, id);

            if (sec == nullptr) {
                SRV_WRN(" - L2: the manifest of %s names no %s section\n", meta.spill_path.c_str(), name);
                return false;
            }

            f.seekg((std::streamoff) sec->offset);
        }

        if (!l2_read_section_units(f, meta.spill_path, name, sec, v, unit_bytes, run, sectioned,
                                   direct.active() ? &direct : nullptr)) {
            return false;
        }

        bytes_read += v.size();

        return true;
    };

    if (!block(L2_SECTION_MAIN, "main", *sink.main) ||
        !block(L2_SECTION_DRFT, "drft", *sink.drft) ||
        (meta.spilled_drft_tail && !block(L2_SECTION_DRFT_TAIL, "draft tail", *sink.drft_tail))) {
        SRV_WRN(" - L2: truncated payload in %s\n", meta.spill_path.c_str());
        if (corrupt) {
            *corrupt = true;
        }
        return false;
    }

    // the checkpoint states this file carries, if any: the reuse loop lands on one of them below the
    // divergence. The block is read for every v4+ file even when this entry has no states to slice out of it - the
    // writer always writes it, and skipping it makes the next block's length come from this one's prefix.
    size_t ckpt_restored = 0;

    if (version >= 4 && !walked) {
        // [l2-arena] the inline states land in their own arena buffers as the section is read: no buffer of the
        // whole section. Each piece is a state in header order; one this restore does not keep is only hashed
        std::vector<l2_piece>                                  pieces;
        std::vector<std::shared_ptr<common_prompt_checkpoint>> got_inline;

        // a checkpoint the record's header names, with room for the state it says is coming
        const auto new_ckpt = [](const auto & m, uint64_t n) {
            auto ckpt      = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = m.n_tokens;
            ckpt->pos_min  = m.pos_min;
            ckpt->pos_max  = m.pos_max;
            // not a task's checkpoint: the reuse loop aborts the server when a checkpoint belonging to a task
            // fails to restore, and state read from a file the previous process wrote can legitimately fail
            ckpt->id_task  = -1;
            ckpt->data_tgt.resize(n);
            return ckpt;
        };

        // ascending by depth: the reuse loop walks this list backwards from the newest
        const auto insert_ckpt = [&](std::shared_ptr<common_prompt_checkpoint> ckpt) {
            auto & ckpts = *sink.ckpts;
            auto   at    = ckpts.begin();
            while (at != ckpts.end() && (*at)->n_tokens < ckpt->n_tokens) {
                ++at;
            }
            ckpts.insert(at, std::shared_ptr<const common_prompt_checkpoint>(std::move(ckpt)));
        };

        // the states the record names in the checkpoint store: read in one call, landing in the buffers the resume
        // reads from. Per state this was a serial buffered read into a buffer of the store's and then a copy - at
        // production size those named states are most of what a restore pulls, and they came in at ~1 GB/s
        std::vector<cache_group_id>  want;
        std::vector<cache_group_dst> dsts;
        std::vector<std::shared_ptr<common_prompt_checkpoint>> got;

        // [shard] over the network a record brings its deepest --cache-tier-peer-ckpt named states only: a turn that
        // continues the conversation resumes at the tip, and each state left behind is ~125 MiB on the wire
        int64_t remote_floor = -1;
        // [shard] --cache-tier-peer-ckpt-lcp: a request that leaves the record below its tip resumes at the deepest
        // state at or below where it leaves, as a local restore would; those are the states fetched
        std::set<int64_t> remote_keep;
        bool              remote_lcp = false;
        if (cache_vfs_remote(meta.spill_path) && peer_ckpt_max >= 0 && (peer_ckpt_lcp || meta.ladder_cut) &&
            meta.want_depth >= 0) {
            std::vector<int64_t> depths;
            for (size_t i = 0; i < meta.spilled_checkpoints.size() && i < meta.spilled_ckpt_named.size(); ++i) {
                if ((meta.spilled_ckpt_named[i].hash_hi != 0 || meta.spilled_ckpt_named[i].hash_lo != 0) &&
                    meta.spilled_checkpoints[i].n_tokens <= meta.want_depth) {
                    depths.push_back(meta.spilled_checkpoints[i].n_tokens);
                }
            }
            std::sort(depths.rbegin(), depths.rend());
            for (size_t k = 0; k < depths.size() && k < (size_t) peer_ckpt_max; ++k) {
                remote_keep.insert(depths[k]);
            }
            remote_lcp = true;
            SRV_INF(" - L2: the request leaves this %d-token record at %d: fetching %zu checkpoint state(s), deepest at %lld\n",
                    meta.n_tokens, meta.want_depth, remote_keep.size(),
                    remote_keep.empty() ? -1LL : (long long) *remote_keep.rbegin());
        } else if (cache_vfs_remote(meta.spill_path) && peer_ckpt_max >= 0) {
            std::vector<int64_t> depths;
            for (size_t i = 0; i < meta.spilled_checkpoints.size() && i < meta.spilled_ckpt_named.size(); ++i) {
                if (meta.spilled_ckpt_named[i].hash_hi != 0 || meta.spilled_ckpt_named[i].hash_lo != 0) {
                    depths.push_back(meta.spilled_checkpoints[i].n_tokens);
                }
            }
            std::sort(depths.rbegin(), depths.rend());
            remote_floor = (size_t) peer_ckpt_max < depths.size() ? (peer_ckpt_max == 0 ? INT64_MAX : depths[peer_ckpt_max - 1]) : -1;
        }

        // [restore-lcp] a local request that leaves the record below its tip resumes at the deepest state at or below
        // where it leaves; the states above that point are dropped at the resume. Of the ones below it only the
        // shallowest is kept: it is the preamble's, which the re-pin below holds for the next conversation
        bool    local_lcp  = false;
        int64_t local_keep = -1;
        int64_t local_min  = -1;
        if (!cache_vfs_remote(meta.spill_path) && (restore_ckpt_lcp || meta.ladder_cut) && meta.want_depth >= 0) {
            local_lcp = true;
            for (size_t i = 0; i < meta.spilled_checkpoints.size() && i < meta.spilled_ckpt_bytes.size(); ++i) {
                const int64_t d = meta.spilled_checkpoints[i].n_tokens;
                if (meta.spilled_ckpt_bytes[i] == 0) {
                    continue;
                }
                if (d <= meta.want_depth && d > local_keep) {
                    local_keep = d;
                }
                if (local_min < 0 || d < local_min) {
                    local_min = d;
                }
            }
            SRV_INF(" - L2: the request leaves this %d-token record at %d: reading the checkpoint states at %lld and %lld only\n",
                    meta.n_tokens, meta.want_depth, (long long) local_min, (long long) local_keep);
        }

        for (size_t i = 0; i < meta.spilled_checkpoints.size() && i < meta.spilled_ckpt_bytes.size(); ++i) {
            const uint64_t n = meta.spilled_ckpt_bytes[i];
            if (n == 0) {
                continue;
            }

            if (local_lcp && meta.spilled_checkpoints[i].n_tokens != local_keep
                    && meta.spilled_checkpoints[i].n_tokens != local_min) {
                const bool named_i = i < meta.spilled_ckpt_named.size()
                    && (meta.spilled_ckpt_named[i].hash_hi != 0 || meta.spilled_ckpt_named[i].hash_lo != 0);
                if (!named_i) {
                    pieces.push_back(l2_piece{ nullptr, (size_t) n }); // read past, hashed, not kept
                }
                continue;
            }

            if (remote_floor >= 0 && i < meta.spilled_ckpt_named.size() &&
                (meta.spilled_ckpt_named[i].hash_hi != 0 || meta.spilled_ckpt_named[i].hash_lo != 0) &&
                meta.spilled_checkpoints[i].n_tokens < remote_floor) {
                continue;
            }

            if (remote_lcp && i < meta.spilled_ckpt_named.size() &&
                (meta.spilled_ckpt_named[i].hash_hi != 0 || meta.spilled_ckpt_named[i].hash_lo != 0) &&
                remote_keep.count(meta.spilled_checkpoints[i].n_tokens) == 0) {
                continue;
            }

            const auto & m = meta.spilled_checkpoints[i];

            // where the bytes are: a v8 record names the store entry and the inline blob holds only the states it
            // does not name
            const bool named = i < meta.spilled_ckpt_named.size()
                && (meta.spilled_ckpt_named[i].hash_hi != 0 || meta.spilled_ckpt_named[i].hash_lo != 0);

            // the depth before the bytes: a state at a depth the entry already holds is read for nothing, and at
            // these sizes nothing is most of the read. A staged read has no entry prompt to consult -
            // install_groups() merges its list and skips the same depths there
            const bool have = sink.entry_prompt && std::any_of(sink.ckpts->begin(), sink.ckpts->end(),
                    [&](const auto & c) { return c->n_tokens == m.n_tokens; });
            if (have) {
                if (!named) {
                    pieces.push_back(l2_piece{ nullptr, (size_t) n }); // the section is walked in order
                }
                continue;
            }

            if (!named) {
                // the arena buffer first: a full arena throws "not now" before any of the section is read
                auto ck = new_ckpt(m, n);
                pieces.push_back(l2_piece{ ck->data_tgt.data(), (size_t) n });
                got_inline.push_back(std::move(ck));
                continue;
            }

            auto ck = new_ckpt(m, n);

            want.push_back(meta.spilled_ckpt_named[i]);
            dsts.push_back(cache_group_dst{ ck->data_tgt.data(), (size_t) n, ck->data_tgt.capacity() });
            got.push_back(std::move(ck));
        }

        {
            const l2_section_ref * sec = nullptr;

            if (sectioned) {
                sec = l2_find_section(sections, L2_SECTION_CKPT);

                if (sec == nullptr) {
                    SRV_WRN(" - L2: the manifest of %s names no checkpoint section\n", meta.spill_path.c_str());
                    return false;
                }

                f.seekg((std::streamoff) sec->offset);
            }

            uint64_t n_section = 0;

            if (!l2_read_section_pieces(f, meta.spill_path, "checkpoint", sec, pieces, unit_bytes, run, sectioned,
                                        direct.active() ? &direct : nullptr, n_section)) {
                SRV_WRN(" - L2: truncated checkpoint states in %s\n", meta.spill_path.c_str());
                if (corrupt) {
                    *corrupt = true;
                }
                return false;
            }

            bytes_read += n_section;

            for (auto & ck : got_inline) {
                insert_ckpt(std::move(ck));
                ckpt_restored++;
            }
        }

        if (!want.empty()) {
            std::string err;

            if (ckpt != nullptr) {
                ckpt->read_many_into(want, dsts, err);
            } else {
                err = "no checkpoint store is open";
            }

            for (size_t k = 0; k < want.size(); ++k) {
                std::string one_err;

                if (!err.empty()) {
                    // one state the store cannot produce fails the whole batch, and a resume point lost is not a
                    // conversation lost: ask for them one by one and keep the ones that answer
                    std::vector<cache_group_id>  one_id  { want[k] };
                    std::vector<cache_group_dst> one_dst { dsts[k] };

                    bool one_ok = false;

                    if (ckpt != nullptr) {
                        ckpt->read_many_into(one_id, one_dst, one_err);
                        one_ok = one_err.empty();
                    }

                    if (!one_ok) {
                        SRV_WRN(" - L2: the checkpoint state at %d tokens of %s is not in the checkpoint store "
                                "(%s): no resume point there\n", (int) got[k]->n_tokens, meta.spill_path.c_str(),
                                ckpt != nullptr ? one_err.c_str() : "no store");
                        continue;
                    }
                }

                bytes_read       += dsts[k].n;
                bytes_ckpt_store += dsts[k].n;

                insert_ckpt(got[k]);
                ckpt_restored++;
            }
        }
    }

    // v6: the rows between the last whole window and the tip. They come back as a span and are
    // installed by install_groups() after the groups, which is the only order that puts one cell per position
    if (meta.spilled_tail) {
        if (!block(L2_SECTION_TAIL, "tail", *sink.tail)) {
            SRV_WRN(" - L2: truncated tail rows in %s\n", meta.spill_path.c_str());
            if (corrupt) {
                *corrupt = true;
            }
            return false;
        }
    }

    if (ckpt_restored > 0) {
        // every depth the record holds, with the bytes its section carries for it: a depth listed with 0 bytes is a
        // resume point the record does not have, and a seat left with fewer states than this line lists lost them
        // after the install, not in the read
        std::string depths;
        for (size_t i = 0; i < meta.spilled_checkpoints.size(); ++i) {
            depths += string_format("%s[n=%d, %llu B]", depths.empty() ? "" : " ",
                    (int) meta.spilled_checkpoints[i].n_tokens,
                    (unsigned long long) (i < meta.spilled_ckpt_bytes.size() ? meta.spilled_ckpt_bytes[i] : 0));
        }

        const auto & ckpts = *sink.ckpts;

        // the deepest state the record carries is the one a truncation or a compaction resumes from, and a pin on
        // it is not in the record: re-pin it here, or the first thinning pass after the restore is free to take it
        // and every restored conversation loses the very depth the trail exists for
        if (!ckpts.empty() && sink.pinned != nullptr) {
            const int64_t deepest = ckpts.front()->n_tokens;
            auto & pinned = *sink.pinned;
            if (std::find(pinned.begin(), pinned.end(), deepest) == pinned.end()) {
                pinned.push_back(deepest);
                SRV_INF(" - L2: re-pinned the deepest restored state (n_tokens = %d)\n", (int) deepest);
            }
        }

        SRV_INF(" - L2: restored %zu checkpoint state%s with the entry (%d tokens), the newest at %d tokens; record depths:%s\n",
                ckpt_restored, ckpt_restored == 1 ? "" : "s", (int) meta.n_tokens,
                (int) ckpts.back()->n_tokens, depths.c_str());
    }

    const double t_ms = (ggml_time_us() - t_start) / 1000.0;

    // what the read took in, not what the record's own size says: a record that names its checkpoint states reads
    // most of what it restores from the checkpoint store, and dividing the file's size by the time the whole read
    // took reported a third of the throughput the drives gave
    SRV_INF(" - L2: restored %7d tokens (%.3f MiB) in %.0f ms (%.2f GB/s) from %s\n",
            meta.n_tokens, bytes_read / (1024.0 * 1024.0), t_ms,
            (bytes_read / 1e9) / (t_ms / 1000.0), meta.spill_path.c_str());
    if (sched_observer * o = sched_observer_get(); o != nullptr && o->stats_on && t_ms > 0.0) {
        o->stats.add(SS_RESTORE_GBPS, sched_stats::tier_bucket(meta.from_peer ? 2 : 1, meta.n_tokens),
                     (bytes_read / 1e9) / (t_ms / 1000.0), ggml_time_ms());
    }

    if (bytes_ckpt_store > 0) {
        SRV_INF(" - L2:   + of those, %.3f MiB were checkpoint states read from the checkpoint store and %.3f MiB "
                "came from the record itself\n", bytes_ckpt_store / (1024.0 * 1024.0),
                (bytes_read - bytes_ckpt_store) / (1024.0 * 1024.0));
    }

    return true;
}

// put a grouped entry's state into a sequence: the record's partial first, then its groups. The order is the
// whole design - a PARTIAL_ONLY read empties the sequence before it fills it while the span read never does,
// so the partial must land first, and the emptying is done here because only the span path has to ask for it
// [mover] what a read needs to know about the record it is reading, copied off the entry so the read can
// happen on another thread
server_prompt_cache::l2_record_meta server_prompt_cache::l2_record_meta::of(const server_prompt_cache_state & st) {
    l2_record_meta m;
    m.spill_path        = st.spill_path;
    m.spill_bytes       = st.spill_bytes;
    m.n_tokens          = st.n_tokens_indexed();
    m.salvaged          = st.salvaged;
    m.has_mtmd          = st.view_indexed() ? st.view_has_mtmd : st.prompt.tokens.has_mtmd;
    m.spilled_tail      = st.spilled_tail;
    m.spilled_drft_tail = st.spilled_drft_tail;
    m.from_peer         = st.from_peer;
    m.groups            = st.groups;
    m.draft_groups      = st.draft_groups;
    m.spilled_checkpoints = st.spilled_checkpoints;
    m.spilled_ckpt_bytes  = st.spilled_ckpt_bytes;
    m.spilled_ckpt_named  = st.spilled_ckpt_named;
    return m;
}

bool server_prompt_cache::l2_record_meta::same_record(const server_prompt_cache_state & st) const {
    return spill_path == st.spill_path && n_tokens == st.n_tokens_indexed() && groups == st.groups;
}

void server_prompt_cache::begin_rows_read(server_prompt_cache_state & state, cache_pack_store::stream & out) {
    begin_group_read(state, state.groups, out);
}

void server_prompt_cache::begin_group_read(const server_prompt_cache_state & state,
        const std::vector<cache_group_id> & ids, cache_pack_store::stream & out, bool reserve) {
    if (ids.empty()) {
        return;
    }

    cache_pack_store * rows = packs.get();

    if (state.from_peer) {
        rows = peer_store(false);
    }

    if (rows == nullptr) {
        return;
    }

    // how many groups are in flight at once. Four reads per device is where a stream over these drives stops
    // improving, and the ring is also what the restore holds in memory: eight groups of a production window is
    // ~60 MiB, where one buffer per group was gigabytes
    size_t ring = 8;

    if (const char * env = std::getenv("LLAMA_SERVER_L2_RING")) {
        ring = (size_t) std::max(1, std::atoi(env));
    }

    // [copies] a peer record's groups are read from the record's own box first: the box that wrote it holds them
    std::string owner;
    if (state.from_peer) {
        const size_t slash = state.spill_path.rfind('/');
        if (slash != std::string::npos) {
            owner = state.spill_path.substr(0, slash);
        }
    }

    if (reserve && reserve_pool != nullptr) {
        out.begin(*rows, ids, ring, reserve_pool.get(), /*no_wait =*/ true, reserve_pool->max_idle_bytes(), owner);
        return;
    }

    out.begin(*rows, ids, ring, nullptr, false, 0, owner);
}

// [restore-slice] a test hook, to make an install slow enough to see against a generating seat: a delay on every
// group the install puts into the sequence, in both shapes. It costs the loop the same time either way, so what a
// test measures is whether the loop got to decode in between, not how fast the disk is
static int64_t l2_install_test_delay_us() {
    static const int64_t us = []() {
        const char * val = std::getenv("LLAMA_SERVER_TEST_INSTALL_DELAY_US");
        return val != nullptr ? (int64_t) std::max(0, std::atoi(val)) : (int64_t) 0;
    }();

    return us;
}

// test only: the first install to reach this row group reads it as a group that does not hash, as a punched or
// corrupt copy does
static bool l2_install_test_fail_group(size_t at) {
    static const long k = []() {
        const char * val = std::getenv("LLAMA_SERVER_TEST_INSTALL_FAIL_GROUP");
        return val != nullptr ? std::atol(val) : -1L;
    }();
    static bool fired = false;

    if (k < 0 || fired || (long) at != k) {
        return false;
    }
    fired = true;
    return true;
}

// test only: a failed install that asks for its restore again is claimed this long after it failed, as a loop busy
// with other launches claims it
static int64_t l2_install_test_retry_claim_delay_ms() {
    static const int64_t ms = []() {
        const char * val = std::getenv("LLAMA_SERVER_TEST_RETRY_CLAIM_DELAY_MS");
        return val != nullptr ? (int64_t) std::max(0, std::atoi(val)) : (int64_t) 0;
    }();

    return ms;
}

// how far a grouped install has got. The order is the whole design, and slicing does not change it: the record's
// non-row state is a PARTIAL_ONLY read, which empties the sequence before it fills it, so it goes first; a span
// read never empties anything, so the row groups follow it in window order and the record's tail after them. The
// draft is a sequence of its own in another context, and losing it costs speculation, not the conversation
enum l2_install_stage {
    L2_INSTALL_PARTIAL,
    L2_INSTALL_ROWS,
    L2_INSTALL_TAIL,
    L2_INSTALL_DRAFT,
    L2_INSTALL_CHECK,
    L2_INSTALL_DONE,
    L2_INSTALL_FAILED,
};

// [restore-slice] one grouped install, so that it can stop between two groups and be picked up by the next pass of
// the loop. For as long as a live job lives, the entry it reads is held (`loading`, which is what unspill() already
// uses for the same reason) and the seat it is filling is marked: a half-installed sequence is in no batch, is
// never saved to the cache and is never evicted
struct server_prompt_cache::l2_install_job {
    uint64_t      key     = 0;   // 0 = not a live job: install_groups() runs one of these on the stack

    // [session-release] the session of the launch that started it, for a commit on a later pass
    std::string   session;
    bool          session_set = false;
    llama_seq_id  seq_id  = -1;
    llama_context * ctx     = nullptr;
    llama_context * ctx_dft = nullptr;

    std::list<server_prompt_cache_state>::iterator it;   // the record, held by it->loading when key != 0

    cache_pack_store * store = nullptr;   // where its groups are: this replica's packs, or the peer's

    // the reads ahead of the install, so a slice never waits on a read nobody had started: the target's rows (the
    // caller started them, or nobody did) and, for a sliced install, the draft's own - opened at once, because the
    // draft's part is the last thing a slice reaches and a read begun there would put a whole disk wait at the end
    cache_pack_store::stream *                    rows     = nullptr;
    std::unique_ptr<cache_pack_store::stream>     rows_own;
    std::unique_ptr<cache_pack_store::stream>     rows_dft;
    bool                                          streamed = false;
    bool                                          reserve  = false; // [l2-reserve] reads through the reserve ring
    bool                                          piecewise = false; // [l2-reserve] a group past the reserve: read in pieces
    bool                                          draft_pieces = false; // the draft's groups likewise
    std::vector<int>                              row_devs, devs_dft; // the devices its groups came off

    l2_install_stage stage = L2_INSTALL_PARTIAL;
    size_t next             = 0;   // the next group of it->groups to install
    size_t next_dft         = 0;
    bool   draft_partial_done = false;
    bool   draft_tail_done    = false;
    bool   no_draft           = false;   // the record left the draft with nothing to install
    bool   draft_ok           = true;    // a draft failure is the speculation's, not the seat's

    // the shape that starts no stream reads every group in one call, and a budget cut can land between two installs
    // made from that one read
    std::vector<cache_group_bytes> bufs;
    bool                           bufs_read = false;
    std::vector<cache_group_bytes> bufs_dft;
    bool                           bufs_dft_read = false;

    size_t  n_fetched = 0, n_skipped = 0, bytes = 0, n_dev = 0;
    size_t  n_draft_fetched = 0, bytes_draft = 0, n_dev_draft = 0;
    int64_t install_us  = 0;   // what the spans cost: the phase line's `installed`
    int64_t t_begin_us  = 0;   // when the install started
    size_t  slices      = 0;   // [restore-slice] passes of the loop it took
    int     lcp_best    = 0;   // what the record covered of the request, for the test tag

    // [restore-slice] the cells this install will take on each side, fixed at the start: the record's span less
    // the windows that hold no rows (hash 0 - they install nothing). install_reserved_cells() answers what is
    // left of it against the sequence's live cell count, and the pool holds that back from every other seat
    size_t  claim_tgt   = 0;
    size_t  claim_dft   = 0;

    std::shared_ptr<server_task_watch> watch;   // [queue-pos] the stream waiting on this install

    // [restore-priced-exit] the price of the prefill this install replaces, from install_begin (0 = not priced),
    // the groups the last pass had in, and what the install covered when it was cut at that price
    int64_t priced_deadline_ms = 0;
    size_t  last_next          = 0;
    size_t  stall_passes       = 0;
    int     partial_tokens     = 0;   // >0: cut at its price, this many positions are in the sequence and stand
    bool    draft_prefix_ok    = false; // the draft's own rows for those positions went into the draft context

    // [peer-wait] the peer stopped answering mid-read: the groups in stay, and the read starts again from `next`
    // once it answers, until `peer_wait_until_ms`. The stream that restarts names its groups from `stream_base`
    size_t      stream_base        = 0;
    int64_t     peer_wait_until_ms = 0;
    int64_t     peer_wait_since_ms = 0;
    int64_t     peer_retry_ms      = 0;
    bool        peer_asked         = false; // a read was started again and no group of it has landed yet

    // [ladder] rung 4: the record names a group no store holds, so only the ids before its window are read and the
    // restore keeps that prefix (a hybrid model: down to the deepest checkpoint below it). 0 = the whole record
    size_t      n_limit            = 0;
    std::string peer_why;

    // [ladder] a group read was answered no for and the state the cut needs (a checkpoint below it) was not read
    // with the record: the restore is asked again, cut before that group, instead of prefilling in full
    bool        ladder_retry       = false;

    // [install-cells] a group that found no cells waits in the stream's held slot for the next pass: the span
    // left nothing behind, so the groups before it stay and the same bytes go in once the pool gives cells back
    bool             held_view          = false;
    size_t           held_i             = 0;
    cache_group_view held_buf;
    int64_t          cells_wait_since_ms = 0;

    int64_t          failed_ms          = 0;     // when it failed: the test hook's claim delay counts from here
    bool             retry_woken        = false; // the test hook's delayed claim has been posted as a wake
};

// [peer-wait] a read that failed because the peer did not answer, not because it answered no: a restart, a link
// that dropped. A status (gone, punched), a hash or a missing group is an answer and is not waited for
static bool l2_peer_unreachable(const std::string & why) {
    if (why.find("http") == std::string::npos || why.find(": status ") != std::string::npos ||
        why.find("does not hash") != std::string::npos || why.find("no group for") != std::string::npos) {
        return false;
    }
    for (const char * s : { " is down", "Could not establish connection", "Failed to read connection",
                            "Failed to write connection", "Connection timed out", "Connection closed by server",
                            "Read timeout" }) {
        if (why.find(s) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// one device a group was read from, counted once for the phase line
static void l2_add_dev(std::vector<int> & devs, int dir) {
    if (dir >= 0 && std::find(devs.begin(), devs.end(), dir) == devs.end()) {
        devs.push_back(dir);
    }
}

// [l2-reserve] one group installed through the reserve buffer in pieces: its bytes are read from the pack a
// buffer's worth at a time and pulled by the span reader as it consumes them, so a group larger than the reserve
// installs instead of rolling the blocking install back. Bounded by the one reserve buffer, whatever the size of
// the group; the hash is computed as the bytes come and a mismatch is a rollback like any other failed group
bool server_prompt_cache::install_group_pieces(cache_pack_store * rows, const cache_group_id & id, llama_context * ctx,
        llama_seq_id seq_id, std::string & why, int64_t & install_us, size_t & bytes, int & dir) {
    if (rows == nullptr || reserve_pool == nullptr || ctx == nullptr) {
        why = "no reserve buffer to install a group through";
        return false;
    }

    cache_buf_pool &  pool = *reserve_pool;
    cache_group_bytes buf;

    if (!buf.reserve(pool.max_idle_bytes(), &pool)) {
        why = "the reserve has no buffer to install a group through";
        return false;
    }

    cache_pack_store::piece_reader rd;

    if (!rd.open(*rows, id, why)) {
        return false;
    }

    XXH3_state_t * st = XXH3_createState();

    if (st == nullptr) {
        why = "cannot make a hash state for a group";
        return false;
    }

    XXH3_128bits_reset(st);

    struct pull_ctx {
        cache_pack_store::piece_reader * rd;
        XXH3_state_t *                   st;
        size_t                           cap;
        std::string *                    err;
    } pc { &rd, st, buf.capacity(), &why };

    const int64_t t_inst = ggml_time_us();
    const size_t  n_inst = llama_state_seq_set_data_span_pull(ctx, buf.data(), buf.capacity(),
            [](void * ud, uint8_t * dst, size_t n) -> size_t {
                auto * c = static_cast<pull_ctx *>(ud);

                const size_t got = c->rd->read(dst, c->cap, n, *c->err);

                if (got != n) {
                    return 0;
                }

                XXH3_128bits_update(c->st, dst, n);

                return n;
            }, &pc, rd.size(), seq_id);

    const XXH128_hash_t h = XXH3_128bits_digest(st);

    XXH3_freeState(st);

    install_us += ggml_time_us() - t_inst;
    dir = rd.dir();

    if (n_inst != rd.size()) {
        if (why.empty()) {
            why = "a group of rows did not install";
        }
        return false;
    }

    if (h.low64 != id.hash_lo || h.high64 != id.hash_hi) {
        why = "group " + id.key.to_string()
            + " does not hash to what the journal says - it is not this conversation's rows";
        return false;
    }

    bytes += rd.size();

    return true;
}

// one step of a grouped install: install until the deadline and return with the job open, or run to the end when
// there is no deadline - which is what install_groups() always did, from this same machine. True once the job has
// reached an end. A budget is only ever checked between groups: a slice is at least one group
bool server_prompt_cache::install_step(l2_install_job & job, const int64_t * deadline_us) {
    const auto out_of_budget = [&]() {
        return deadline_us != nullptr && ggml_time_us() >= *deadline_us;
    };

    llama_memory_t mem = llama_get_memory(job.ctx);

    const auto rollback = [&](const std::string & why) {
        // nothing half-installed is left behind: a sequence that comes back from a record is either that
        // conversation or empty, and the caller prefills on false
        llama_memory_seq_rm(mem, job.seq_id, -1, -1);

        // [draft-state] and the draft goes with it. The seat prefills this conversation again from scratch, so a
        // draft KV left holding the conversation that had the seat before sits at positions this prompt does not
        // have: every speculative batch is rejected and the task runs at acceptance 0, which then sticks to the
        // seat for every task after it (measured in production: 93 tasks over 30 minutes). An empty draft sequence
        // tracks the target again from the next batch, so dropping it costs a re-warm and nothing else
        if (job.ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(job.ctx_dft), job.seq_id, -1, -1);
            SRV_INF(" - L2: the restore failed: dropped the seat's draft KV for sequence %d\n", (int) job.seq_id);
        }

        if (job.ladder_retry) {
            SRV_WRN(" - L2: [ladder] cannot restore %d tokens from %zu row groups: %s - the restore is asked again, "
                    "cut before that group\n", (int) job.it->prompt.n_tokens(), job.it->groups.size(), why.c_str());
        } else {
            SRV_WRN(" - L2: cannot restore %d tokens from %zu row groups: %s - the prompt will be processed in full\n",
                    (int) job.it->prompt.n_tokens(), job.it->groups.size(), why.c_str());
        }

        job.stage     = L2_INSTALL_FAILED;
        job.failed_ms = ggml_time_ms();
    };

    // [install-cells] a group that found no cells waits for them, bounded by the price of the prefill the install
    // replaces. The span undid itself, so what landed before it stays. Any other failure goes to the ladder
    const auto install_cells_wait = [&](size_t at) -> bool {
        const int64_t free = llama_memory_n_cells_free(mem);
        const int     wsz  = at < job.it->groups.size() ? job.it->groups[at].key.n_window : 0;

        if (free < 0 || wsz <= 0 || free >= wsz || job.priced_deadline_ms <= 0) {
            return false;
        }

        const int64_t now = ggml_time_ms();

        if (job.cells_wait_since_ms == 0) {
            job.cells_wait_since_ms = now;
            n_install_cell_waits.fetch_add(1, std::memory_order_relaxed);
            SRV_WRN(" - L2: [install-cells] row group %zu of %zu found %lld free cells for its %d: the install keeps "
                    "its %zu groups and waits for cells, up to %lld ms\n", at, job.it->groups.size(), (long long) free,
                    wsz, job.next, (long long) std::max<int64_t>(0, job.priced_deadline_ms - now));
            SRV_DBG("%s", "__TEST_TAG_INSTALL_CELLS_WAIT__\n");
        }

        return now < job.priced_deadline_ms;
    };

    // [ladder] a group that did not go in leaves the groups before it: rung 4 keeps them down to the deepest
    // checkpoint read with the record. Without one, a record still on disk is asked again through the room check
    const auto install_short_span = [&](size_t at) {
        if (job.key != 0 && job.next > 0) {
            SRV_WRN(" - L2: [ladder] row group %zu of %zu did not install: rung 4 at the %zu groups before it\n", at,
                    job.it->groups.size(), job.next);
            if (install_salvage_commit(job)) {
                return;
            }
        }

        job.ladder_retry = job.key != 0 && job.it->spilled() && job.it->n_short_retries == 0 && !job.it->groups.empty() &&
                         job.it->groups[0].key.pos_lo == 0 && !job.it->prompt.tokens.has_media();
        if (job.ladder_retry) {
            job.it->n_short_retries++;
        }

        rollback("a group of rows did not install");
    };

    // the state a span does not carry. for a pure attention model this is a handful of framing bytes and the
    // read is a no-op inside the cache; for a hybrid it is the recurrent state, which has no position to be a
    // group of
    if (job.stage == L2_INSTALL_PARTIAL) {
        llama_memory_seq_rm(mem, job.seq_id, -1, -1);

        // the seat's previous draft rows go with its target rows: every draft path below empties the sequence
        // anyway, and kept through the row stage they are cells the job's draft claim is charged for again
        if (job.ctx_dft != nullptr && llama_get_memory(job.ctx_dft) != mem) {
            llama_memory_seq_rm(llama_get_memory(job.ctx_dft), job.seq_id, -1, -1);
        }

        if (!job.it->data.main.empty()) {
            const size_t size = job.it->data.main.size();
            const size_t n    = llama_state_seq_set_data_ext(job.ctx,
                    reinterpret_cast<const uint8_t *>(job.it->data.main.data()), size, job.seq_id,
                    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            if (n != size) {
                rollback("the non-row state did not install");
                return true;
            }
        }

        for (const auto & g : job.it->groups) {
            if (g.hash_hi == 0 && g.hash_lo == 0) {
                // a window this conversation held no rows in - the list says "nothing here", and there is nothing
                // to fetch. it is not a gap: the positions are covered, they are just empty
                job.n_skipped++;
            }
        }

        job.stage = L2_INSTALL_ROWS;
    }

    while (job.stage == L2_INSTALL_ROWS) {
        if (job.streamed) {
            // each group is installed as its read and verify finish: by the time the record's payload is in, the ring's
            // first groups already are, and the rest arrive while the earlier ones install. A group that cannot be read
            // stops the stream at its turn, so nothing past the hole is installed and the rollback empties the sequence
            size_t            i = 0;
            cache_group_view  buf;
            std::string       why;

            const bool held = job.held_view;
            if (held) {
                // the stream still holds this group's slot: nothing asked it for the next one since
                i             = job.held_i;
                buf           = job.held_buf;
                job.held_view = false;
            }

            // [peer-wait] the peer is away: ask again once a second, from the group the install stopped at
            if (!held && job.rows == nullptr) {
                const int64_t now = ggml_time_ms();

                if (now >= job.peer_wait_until_ms) {
                    rollback(job.peer_why + " - the peer did not come back in " +
                             std::to_string(now - job.peer_wait_since_ms) + " ms");
                    return true;
                }
                if (now < job.peer_retry_ms || cache_vfs_down(job.it->spill_path)) {
                    return false;
                }
                job.peer_retry_ms = now + 1000;

                const std::vector<cache_group_id> rest(job.it->groups.begin() + (ptrdiff_t) job.next,
                                                       job.it->groups.end());
                const bool has_rows = std::any_of(rest.begin(), rest.end(), [](const cache_group_id & g) {
                    return g.hash_hi != 0 || g.hash_lo != 0;
                });

                if (!has_rows) {
                    job.stage = L2_INSTALL_TAIL;
                    break;
                }

                auto s = std::make_unique<cache_pack_store::stream>();
                begin_group_read(*job.it, rest, *s, job.reserve);

                if (!s->started()) {
                    return false;
                }

                job.rows_own    = std::move(s);
                job.rows        = job.rows_own.get();
                job.stream_base = job.next;
                job.peer_asked  = true;

                // the draft's read failed with the target's: nothing of it is installed before the target's rows, so
                // it starts over whole
                if (job.rows_dft != nullptr && !job.it->draft_groups.empty()) {
                    auto d = std::make_unique<cache_pack_store::stream>();
                    begin_group_read(*job.it, job.it->draft_groups, *d);
                    job.rows_dft = std::move(d);
                }
            }

            // [shard] sliced, the loop does not wait for a group still on its way: the next pass installs it
            if (!held && deadline_us != nullptr && !job.rows->wait_ready(200)) {
                return false;
            }

            bool got = held;
            if (!held) {
                got = job.rows->next(i, buf, why);
                if (got && l2_install_test_fail_group(job.stream_base + i)) {
                    got = false;
                    why = "test: row group " + std::to_string(job.stream_base + i) + " does not hash";
                }
            }

            if (!got) {
                if (!why.empty()) {
                    job.rows->cancel();

                    // [peer-wait] a peer that restarts is back in about a minute, and the prefill this restore
                    // replaces is minutes: wait for it, bounded by that price, instead of throwing the rows away
                    if (deadline_us != nullptr && restore_peer_wait_ms > 0 && job.it->from_peer &&
                        l2_peer_unreachable(why)) {
                        const int64_t now = ggml_time_ms();

                        const bool first = job.peer_wait_until_ms == 0;
                        if (first) {
                            job.peer_wait_since_ms = now;
                            job.peer_wait_until_ms = now + restore_peer_wait_ms;
                            if (job.priced_deadline_ms > 0) {
                                job.peer_wait_until_ms = std::min(job.peer_wait_until_ms,
                                                                  std::max(now, job.priced_deadline_ms));
                            }
                            n_peer_waits++;
                        }
                        if (now < job.peer_wait_until_ms) {
                            job.peer_why      = why;
                            job.peer_retry_ms = now + 1000;
                            job.rows          = nullptr;
                            job.rows_own.reset();

                            if (first) {
                                SRV_WRN(" - L2: the peer does not answer (%s): the restore of %d tokens keeps %zu of %zu "
                                        "row groups and waits for it up to %lld ms\n", why.c_str(),
                                        (int) job.it->prompt.n_tokens(), job.next, job.it->groups.size(),
                                        (long long) (job.peer_wait_until_ms - now));
                                SRV_DBG("%s", "__TEST_TAG_RESTORE_PEER_WAIT__\n");
                            }
                            job.peer_asked = false;
                            return false;
                        }
                    }

                    // [ladder] a group the peer answered no for (punched, gone) or that does not verify: the groups
                    // before it are in, so the restore keeps that prefix (rung 4) instead of throwing it away
                    // the stream already dropped every copy that failed from its store's index, so the next restore of
                    // this record cuts before the group at once when no copy is left. Not a set of ids kept here: one
                    // box's punched copy says nothing of another's (lu2 23:42:59 cut a second record at a group lu1
                    // and lu3 held, because a local copy had failed its hash)
                    const bool marked_bad = !l2_peer_unreachable(why) && job.next < job.it->groups.size() &&
                        (why.find("status ") != std::string::npos || why.find("does not hash") != std::string::npos);
                    if (job.next > 0 && !l2_peer_unreachable(why)) {
                        SRV_WRN(" - L2: [ladder] a row group did not read (%s): rung 4 at the %zu groups before it\n",
                                why.c_str(), job.next);
                        if (install_salvage_commit(job)) {
                            return true;
                        }
                    }
                    // the record read brought only the state its tip needs: a hybrid cut below that has nothing to
                    // resume from here, but the record may hold a checkpoint below the cut. Asked again, the restore
                    // cuts before the bad group at once and its read fetches that checkpoint
                    if (marked_bad && job.next > 0 && job.it->spilled() && job.it->groups[0].key.pos_lo == 0 &&
                        !job.it->prompt.tokens.has_media()) {
                        job.ladder_retry = true;
                    }

                    rollback(why.c_str());

                    return true;
                }

                job.n_dev = job.rows->n_devices();

                // [ladder] rung 4: the groups before the hole are in, the rest is prefilled
                if (job.n_limit > 0) {
                    job.rows->cancel();
                    if (!install_salvage_commit(job)) {
                        // the group went missing after the record was read for its tip: the checkpoint below the
                        // cut is in the record, and a restore asked again reads it
                        const llama_pos cut = job.it->groups[std::min(job.n_limit, job.it->groups.size() - 1)].key.pos_lo;
                        job.ladder_retry = job.it->spilled() && std::any_of(job.it->spilled_checkpoints.begin(),
                            job.it->spilled_checkpoints.end(),
                            [&](const common_prompt_checkpoint & c) { return c.n_tokens > 0 && c.n_tokens <= cut; });
                        rollback("the prefix before a missing row group has no state to resume from");
                    }
                    return true;
                }

                job.stage = L2_INSTALL_TAIL;
                if (job.reserve) {
                    // [l2-reserve] the target's ring gives its buffers back before the draft's ring needs them
                    job.rows->cancel();
                }
                break;
            }

            const int64_t t_inst = ggml_time_us();
            const size_t  n_inst = llama_state_seq_set_data_span(job.ctx, buf.data(), buf.size(), job.seq_id);

            job.install_us += ggml_time_us() - t_inst;

            if (n_inst != buf.size()) {
                const size_t at = job.stream_base + i;

                if (deadline_us != nullptr && install_cells_wait(at)) {
                    job.held_view = true;
                    job.held_i    = i;
                    job.held_buf  = buf;

                    return false;
                }

                job.rows->cancel();
                install_short_span(at);

                return true;
            }

            if (job.cells_wait_since_ms != 0) {
                SRV_INF(" - L2: [install-cells] row group %zu of %zu went in after %lld ms waiting for cells\n",
                        job.stream_base + i, job.it->groups.size(),
                        (long long) (ggml_time_ms() - job.cells_wait_since_ms));
                job.cells_wait_since_ms = 0;
            }

            job.n_fetched++;
            n_groups_installed.fetch_add(1, std::memory_order_relaxed);
            job.bytes += buf.size();
            job.next   = job.stream_base + i + 1;

            if (job.peer_asked) {
                job.peer_asked = false;
                SRV_INF(" - L2: the peer answers again after %lld ms: the restore read on to row group %zu of %zu\n",
                        (long long) (ggml_time_ms() - job.peer_wait_since_ms), job.next, job.it->groups.size());
                SRV_DBG("%s", "__TEST_TAG_RESTORE_PEER_BACK__\n");
            }

            if (const int64_t delay = l2_install_test_delay_us()) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay));
            }
        } else if (job.piecewise) {
            // [l2-reserve] a group larger than the reserve cannot be held whole in the one buffer: each group is
            // read through it in pieces and installed as the span reader consumes them
            while (job.next < job.it->groups.size()) {
                const cache_group_id & g = job.it->groups[job.next];

                if (g.hash_hi != 0 || g.hash_lo != 0) {
                    std::string why;
                    int         dir = -1;

                    if (!install_group_pieces(job.store, g, job.ctx, job.seq_id, why, job.install_us, job.bytes, dir)) {
                        rollback(why.c_str());

                        return true;
                    }

                    job.n_fetched++;
                    n_groups_installed.fetch_add(1, std::memory_order_relaxed);
                    l2_add_dev(job.row_devs, dir);

                    if (const int64_t delay = l2_install_test_delay_us()) {
                        std::this_thread::sleep_for(std::chrono::microseconds(delay));
                    }
                }

                job.next++;

                if (out_of_budget()) {
                    return false;
                }
            }

            job.n_dev = job.row_devs.size();
            job.stage = L2_INSTALL_TAIL;
            break;
        } else {
            // every group of the record in one call, for a caller that started no stream: the store looks up where each
            // lives and reads each pack file on several threads at once, directly into these buffers
            if (!job.bufs_read) {
                std::string err;

                job.n_dev = job.store->read_many(job.it->groups, job.bufs, err);

                if (!err.empty()) {
                    rollback(err.c_str());

                    return true;
                }

                job.bufs_read = true;
            }

            while (job.next < job.bufs.size()) {
                if (!job.bufs[job.next].empty()) {
                    const cache_group_bytes & buf = job.bufs[job.next];

                    const int64_t t_inst = ggml_time_us();
                    const size_t  n_inst = llama_state_seq_set_data_span(job.ctx, buf.data(), buf.size(), job.seq_id);

                    job.install_us += ggml_time_us() - t_inst;

                    if (n_inst != buf.size()) {
                        // the buffers stay the job's, so a group short of cells is installed again next pass
                        if (deadline_us != nullptr && install_cells_wait(job.next)) {
                            return false;
                        }

                        install_short_span(job.next);

                        return true;
                    }

                    job.n_fetched++;
                    n_groups_installed.fetch_add(1, std::memory_order_relaxed);
                    job.bytes += buf.size();

                    job.bufs[job.next].release();

                    if (const int64_t delay = l2_install_test_delay_us()) {
                        std::this_thread::sleep_for(std::chrono::microseconds(delay));
                    }
                }

                job.next++;

                if (out_of_budget()) {
                    return false;
                }
            }

            job.stage = L2_INSTALL_TAIL;
            break;
        }

        if (out_of_budget()) {
            return false;
        }
    }

    // the rows past the last whole window, which no group names and this record carries. A span like any
    // other, installed after the groups because it covers the positions after theirs
    if (job.stage == L2_INSTALL_TAIL) {
        const size_t bytes_tail = job.it->data.tail.size();

        if (bytes_tail > 0) {
            if (llama_state_seq_set_data_span(job.ctx, reinterpret_cast<const uint8_t *>(job.it->data.tail.data()),
                                              bytes_tail, job.seq_id) != bytes_tail) {
                rollback("the tail rows did not install");
                return true;
            }
        }

        job.stage = L2_INSTALL_DRAFT;
    }

    // the draft's rows are its own sequence in its own context, and their own list. A failure here costs the
    // speculation a prefill, not the conversation: the target's state is in and stays
    const size_t bytes_drft_tail = job.it->drft_tail.size();

    if (job.stage == L2_INSTALL_DRAFT) {
        if (!job.draft_ok) {
            // a draft that failed earlier in this install has already been rolled back. The target's state is in and
            // stays, and the seat drafts nothing over the hole the rollback left
            job.stage = L2_INSTALL_CHECK;
        } else if (!job.it->draft_groups.empty() || !job.it->data.drft.empty() || bytes_drft_tail > 0) {
            llama_memory_t mem_dft = job.ctx_dft != nullptr ? llama_get_memory(job.ctx_dft) : nullptr;

            const auto draft_rollback = [&](const std::string & why) {
                if (mem_dft != nullptr) {
                    llama_memory_seq_rm(mem_dft, job.seq_id, -1, -1);
                }
                SRV_WRN(" - L2: cannot restore the draft of %d tokens from %zu row groups: %s - it will be prefilled again\n",
                        (int) job.it->prompt.n_tokens(), job.it->draft_groups.size(), why.c_str());
                job.draft_ok = false;
            };

            if (job.ctx_dft == nullptr) {
                draft_rollback("this server has no draft context");
            } else if (job.it->data.drft.empty()) {
                draft_rollback("the record carries no draft state to install the rows on");
            } else if (!job.draft_partial_done) {
                const size_t size = job.it->data.drft.size();

                // [draft-reinstall] empty the draft's sequence before installing, as the target's install does above:
                // the partial state and the spans only ADD, so a draft still holding this conversation's rows - a
                // diverged reuse, a re-install of the same sequence - would keep both copies and price the next
                // resume at two cells per position
                llama_memory_seq_rm(mem_dft, job.seq_id, -1, -1);

                // PARTIAL_ONLY for the draft as for the target: the rows in its own sections are the rest
                if (llama_state_seq_set_data_ext(job.ctx_dft,
                        reinterpret_cast<const uint8_t *>(job.it->data.drft.data()),
                        size, job.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size) {
                    draft_rollback("the non-row draft state did not install");
                } else {
                    job.draft_partial_done = true;
                }
            }

            // the draft's rows, sliced the same way as the target's: from a stream when the install has one (its read
            // began with the target's, so the ring is already full by the time a slice gets here), in one read when
            // it has none
            // [l2-ring] an install that came without one starts it here, not a read of every draft group at once
            if (job.draft_ok && job.next_dft == 0 && !job.bufs_dft_read && job.rows_dft == nullptr &&
                    !job.draft_pieces && !job.it->draft_groups.empty()) {
                auto s = std::make_unique<cache_pack_store::stream>();
                begin_group_read(*job.it, job.it->draft_groups, *s, job.reserve);
                if (s->started()) {
                    job.rows_dft = std::move(s);
                } else if (s->too_big()) {
                    // [l2-reserve] the draft's group is larger than the reserve as well: read it through the
                    // reserve buffer in pieces, as the target's groups are
                    job.draft_pieces = true;
                }
            }
            while (job.draft_ok && job.next_dft < job.it->draft_groups.size()) {
                if (job.rows_dft != nullptr && job.rows_dft->started()) {
                    size_t            i = 0;
                    cache_group_view  buf;
                    std::string       why;

                    if (deadline_us != nullptr && !job.rows_dft->wait_ready(200)) {
                        return false;
                    }

                    if (!job.rows_dft->next(i, buf, why)) {
                        if (!why.empty()) {
                            job.rows_dft->cancel();
                            draft_rollback(why.c_str());
                            break;
                        }

                        job.n_dev_draft = job.rows_dft->n_devices();
                        job.next_dft    = job.it->draft_groups.size();
                        break;
                    }

                    if (llama_state_seq_set_data_span(job.ctx_dft, buf.data(), buf.size(), job.seq_id) != buf.size()) {
                        job.rows_dft->cancel();
                        draft_rollback("a group of draft rows did not install");
                        break;
                    }

                    job.n_draft_fetched++;
                    job.bytes_draft += buf.size();
                    job.next_dft     = i + 1;

                    if (const int64_t delay = l2_install_test_delay_us()) {
                        std::this_thread::sleep_for(std::chrono::microseconds(delay));
                    }
                } else if (job.draft_pieces) {
                    // [l2-reserve] the draft's groups go through the reserve buffer in pieces too
                    const cache_group_id & g = job.it->draft_groups[job.next_dft];

                    if (g.hash_hi != 0 || g.hash_lo != 0) {
                        std::string why;
                        int         dir = -1;
                        int64_t     dft_us = 0;

                        if (!install_group_pieces(job.store, g, job.ctx_dft, job.seq_id, why, dft_us,
                                job.bytes_draft, dir)) {
                            draft_rollback(why.c_str());
                            break;
                        }

                        job.n_draft_fetched++;
                        l2_add_dev(job.devs_dft, dir);

                        if (const int64_t delay = l2_install_test_delay_us()) {
                            std::this_thread::sleep_for(std::chrono::microseconds(delay));
                        }
                    }

                    job.next_dft++;
                    job.n_dev_draft = job.devs_dft.size();
                } else {
                    if (!job.bufs_dft_read) {
                        std::string err_dft;

                        job.n_dev_draft = job.store->read_many(job.it->draft_groups, job.bufs_dft, err_dft);

                        if (!err_dft.empty()) {
                            draft_rollback(err_dft.c_str());
                            break;
                        }

                        job.bufs_dft_read = true;
                    }

                    if (job.next_dft < job.bufs_dft.size() && !job.bufs_dft[job.next_dft].empty()) {
                        const cache_group_bytes & buf = job.bufs_dft[job.next_dft];

                        if (llama_state_seq_set_data_span(job.ctx_dft, buf.data(), buf.size(), job.seq_id)
                                != buf.size()) {
                            draft_rollback("a group of draft rows did not install");
                            break;
                        }

                        job.n_draft_fetched++;
                        job.bytes_draft += buf.size();

                        job.bufs_dft[job.next_dft].release();

                        if (const int64_t delay = l2_install_test_delay_us()) {
                            std::this_thread::sleep_for(std::chrono::microseconds(delay));
                        }
                    }

                    job.next_dft++;
                }

                if (out_of_budget()) {
                    return false;
                }
            }

            if (job.draft_ok && !job.draft_tail_done && bytes_drft_tail > 0) {
                if (llama_state_seq_set_data_span(job.ctx_dft,
                        reinterpret_cast<const uint8_t *>(job.it->drft_tail.data()),
                        bytes_drft_tail, job.seq_id) != bytes_drft_tail) {
                    draft_rollback("the draft tail rows did not install");
                } else {
                    job.draft_tail_done = true;
                }
            }

            if (job.draft_ok) {
                if (job.n_draft_fetched > 0) {
                    SRV_INF(" - L2:   + the draft came back as %zu row group%s (%.3f MiB), read from %zu device%s\n",
                            job.n_draft_fetched, job.n_draft_fetched == 1 ? "" : "s",
                            job.bytes_draft / (1024.0 * 1024.0), job.n_dev_draft,
                            job.n_dev_draft == 1 ? "" : "s");
                }

                job.stage = L2_INSTALL_CHECK;
            } else {
                job.stage = L2_INSTALL_CHECK;
            }
        } else if (job.ctx_dft != nullptr) {
            // [draft-state] the record carries no draft material, so nothing above touched the draft: the seat's draft
            // KV may still hold the conversation that had the seat before, while the target has just been installed
            // from the record. Those cells sit at positions this conversation does not have, so every speculative batch
            // is rejected. Drop them, and draft nothing over the hole they leave until a prefill fills it
            llama_memory_seq_rm(llama_get_memory(job.ctx_dft), job.seq_id, -1, -1);
            SRV_INF(" - L2: the record carries no draft state: dropped the seat's draft KV for sequence %d\n",
                    (int) job.seq_id);
            job.no_draft = true;
            job.stage    = L2_INSTALL_CHECK;
        } else {
            job.stage = L2_INSTALL_CHECK;
        }
    }

    if (job.stage == L2_INSTALL_CHECK) {
        // a window named with no hash is one whose span held no rows when the record was written. For a cache of
        // per-token rows that is a hole where the conversation was, and the answer built over it is wrong rather than
        // short, so a record that names one cannot install. A sliding-window model's rows are never grouped (grouping
        // is refused for it) and a recurrent state resumes from a checkpoint, so neither reaches this check
        if (!state_recurrent) {
            size_t n_empty = 0;

            for (const auto & g : job.it->groups) {
                if (g.hash_hi == 0 && g.hash_lo == 0) {
                    n_empty++;
                }
            }

            if (n_empty > 0) {
                rollback("the record names windows whose rows are not in the cache");
                return true;
            }
        }

        job.stage = L2_INSTALL_DONE;

        install_report(job);
    }

    return job.stage == L2_INSTALL_DONE || job.stage == L2_INSTALL_FAILED;
}

// [restore-priced-exit] the record's prompt as far as the sequence holds it: the tokens the rows stand for, and
// nothing above them - a checkpoint past the cut is a state of positions the seat does not have, and a pin or a
// turn boundary there would keep or name one
static void l2_prompt_trim_to(server_prompt & p, int covered) {
    // keep_first, not get_tokens(): a server with a projector marks every prompt has_mtmd, and get_tokens()
    // asserts on that even for a text-only prompt (lu2 12-29 05:40:10, the first rung-4 cut with --mmproj)
    if ((size_t) std::max(covered, 0) < p.tokens.size()) {
        p.tokens.keep_first((size_t) std::max(covered, 0));
    }

    // the list is deepest first
    while (!p.checkpoints.empty() && p.checkpoints.front()->n_tokens > covered) {
        p.checkpoints.pop_front();
    }

    const auto drop_above = [covered](std::vector<int64_t> & v) {
        v.erase(std::remove_if(v.begin(), v.end(), [covered](int64_t t) { return t > covered; }), v.end());
    };

    drop_above(p.pinned_n_tokens);
    drop_above(p.turn_start_n_tokens);
    p.delta_pins.erase(std::remove_if(p.delta_pins.begin(), p.delta_pins.end(),
            [covered](const server_prompt_delta_pin & pin) { return pin.n_tokens > covered; }), p.delta_pins.end());

    if (p.preamble_pin >= covered) {
        p.preamble_pin = -1;
    }
    if (p.n_system >= covered) {
        p.n_system = -1;
    }
    if (p.last_user_pos >= covered) {
        p.last_user_pos = -1;
    }
}

// [restore-priced-exit] how far the row groups a job has put in go, in tokens. The record's groups are the windows
// of its span in order, so a prefix of them covers the positions from zero up to the end of the last whole one.
// Nothing covers a recurrent or hybrid model (its state lives at the record's tip, one place, and has no depth to
// resume from) or a media prompt (positions are not tokens there), and a list that does not start at window zero
// is not a prefix at all: those are rolled back, not cut
int server_prompt_cache::install_covered_tokens(const l2_install_job & job) const {
    const std::vector<cache_group_id> & ids = job.it->groups;

    if (state_recurrent || ids.empty() || job.next == 0 || job.next > ids.size()) {
        return 0;
    }
    if (job.it->prompt.tokens.has_media() || ids[0].key.n_window <= 0 || ids[0].key.pos_lo != 0) {
        return 0;
    }

    const std::vector<cache_group_id> head(ids.begin(), ids.begin() + (ptrdiff_t) job.next);
    int covered = l2_list_windows(head) * ids[job.next - 1].key.n_window;
    const int n = (int) job.it->prompt.n_tokens();

    if (covered > n) {
        covered = n;   // the record's span ends inside its last window
    }

    return covered > 0 ? covered : 0;
}

// [restore-priced-exit] the restore has cost the prefill it was saving: stop reading groups and keep what landed.
// The sequence holds the record's positions [0, covered) and nothing above them, because the cut only ever happens
// in the ROWS stage, before the tail rows and the draft. The seat is handed a prompt of that length and prefills
// the remainder - exact, because those rows are this conversation's own, not an approximation of them
bool server_prompt_cache::install_partial_commit(l2_install_job & job) {
    const int covered = install_covered_tokens(job);

    if (covered <= 0) {
        return false;
    }

    job.partial_tokens = covered;
    job.stage          = L2_INSTALL_DONE;
    job.it->read_by_restore = true;   // the rows it did read went into a sequence

    // the draft's half of the same prefix goes in with it: a seat whose draft is shorter than its target drafts
    // nothing the target accepts, and after the cut nothing decodes the prefix again to build it
    job.draft_prefix_ok = install_draft_prefix(job, covered);

    if (job.rows_own != nullptr) {
        job.rows_own->cancel();   // nothing past the group it stopped at is wanted
    }
    if (job.rows_dft != nullptr) {
        job.rows_dft->cancel();
    }

    install_report_partial(job);

    return true;
}

// [ladder] how many leading ids of the record a read finds bytes for. A peer's view that lacks one is refreshed and
// asked again: a record forwarded a moment ago names groups the view has not read back from the journals yet
size_t server_prompt_cache::rows_held_prefix(server_prompt_cache_state & st, cache_pack_store * store) {
    if (store == nullptr) {
        return 0;
    }

    const auto first_missing = [&]() {
        size_t k = 0;
        while (k < st.groups.size() && store->readable(st.groups[k])) {
            k++;
        }
        return k;
    };

    size_t k = first_missing();

    if (k < st.groups.size() && st.from_peer) {
        size_t n_groups = 0;
        refresh_peer_stores(n_groups);
        const size_t again = first_missing();
        SRV_INF(" - L2: [ladder] the peer's view lacked row group %zu of %zu: refreshed (%zu groups read back), now %s\n",
                k, st.groups.size(), n_groups, again == st.groups.size() ? "whole" : "still missing one");
        k = again;
    }

    return k;
}

// [ladder] the depth the record's payload read is asked for: a hybrid model resumes a rung-4 cut from a checkpoint
// at or below the missing group, so that is the state the read has to bring
int server_prompt_cache::ladder_depth(server_prompt_cache_state & st, int want_depth) {
    if (!state_recurrent || st.groups.empty()) {
        return want_depth;
    }
    cache_pack_store * store = st.from_peer ? peer_store(false) : packs.get();
    const size_t       held  = rows_held_prefix(st, store);
    if (held >= st.groups.size()) {
        return want_depth;
    }
    const int cut   = st.groups[held].key.pos_lo;
    ladder_cut_next = want_depth < 0 ? cut : std::min(want_depth, cut);
    return ladder_cut_next;
}

// [ladder] rung 4: the record's groups before a missing one are installed. The sequence keeps their positions; a
// hybrid model keeps them down to the deepest checkpoint below the cut, whose state replaces the record's tip state.
// The seat prefills the rest, as after a priced cut
bool server_prompt_cache::install_salvage_commit(l2_install_job & job) {
    const std::vector<cache_group_id> & ids = job.it->groups;

    if (job.next == 0 || job.next > ids.size() || ids[0].key.n_window <= 0 || ids[0].key.pos_lo != 0 ||
        job.it->prompt.tokens.has_media()) {
        return false;
    }

    const int wsize = ids[0].key.n_window;
    const int n_tok = (int) job.it->prompt.n_tokens();
    const int cut   = std::min(n_tok, (int) ids[std::min(job.next, ids.size() - 1)].key.pos_lo);
    int       keep  = std::min(cut, l2_list_windows(std::vector<cache_group_id>(ids.begin(), ids.begin() + (ptrdiff_t) job.next)) * wsize);

    llama_memory_t mem = llama_get_memory(job.ctx);

    std::shared_ptr<const common_prompt_checkpoint> ck;
    common_state_buf rb;   // [ckpt-tier] a tiered state's bytes, read back for this install only

    if (state_recurrent) {
        // the list is deepest first
        for (const auto & c : job.it->prompt.checkpoints) {
            if (c && c->n_tokens > 0 && c->n_tokens <= keep && c->has_tgt()) {
                ck = c;
                break;
            }
        }
        if (!ck) {
            return false;
        }
        bool loaded = false;
        if (!ck->data_tgt.empty()) {
            loaded = ck->load_tgt(job.ctx, job.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        } else {
            std::string err;
            try {
                loaded = ckpt_read_back(*ck, rb, err) &&
                         llama_state_seq_set_data_ext(job.ctx, rb.data(), rb.size(), job.seq_id,
                                                      LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == rb.size();
            } catch (const common_state_buf_full &) {
                n_ckpt_readback_refused++;
                SRV_WRN("%s", " - L2: [ckpt-tier] no room in the state arena to read the checkpoint back: the cut waits\n");
                return false;
            }
            if (!loaded && !err.empty()) {
                SRV_WRN(" - L2: [ckpt-tier] the checkpoint at %d tokens did not read back (%s)\n", (int) ck->n_tokens,
                        err.c_str());
            }
        }
        if (!loaded) {
            return false;
        }
        llama_memory_seq_rm(mem, job.seq_id, ck->pos_max + 1, -1);
        keep = (int) ck->n_tokens;
    }

    if (keep <= 0) {
        return false;
    }
    if (!ck) {
        llama_memory_seq_rm(mem, job.seq_id, keep, -1);   // a partly installed window above the cut goes
    }

    // the draft's rows for the same windows, cut where the target is cut
    job.draft_prefix_ok = install_draft_prefix(job, (keep + wsize - 1) / wsize * wsize);
    if (job.draft_prefix_ok && job.ctx_dft != nullptr && llama_get_memory(job.ctx_dft) != mem) {
        llama_memory_t mem_dft = llama_get_memory(job.ctx_dft);
        if (ck && !ck->data_dft.empty() && !ck->load_dft(job.ctx_dft, job.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            llama_memory_seq_rm(mem_dft, job.seq_id, -1, -1);
            job.draft_prefix_ok = false;
        } else {
            llama_memory_seq_rm(mem_dft, job.seq_id, keep, -1);
        }
    }
    if (job.rows_dft != nullptr) {
        job.rows_dft->cancel();
    }

    // the seat's write cursor names only the windows the sequence holds whole
    job.next           = l2_list_ids_for(ids, keep / wsize);
    job.partial_tokens = keep;
    job.stage          = L2_INSTALL_DONE;
    job.it->read_by_restore = true;
    n_ladder_salvaged++;

    SRV_WRN(" - L2: [ladder] rung 4: the restore of %d tokens keeps %d%s and prefills the other %d\n", n_tok, keep,
            ck ? " (the deepest checkpoint below the missing group)" : "", n_tok - keep);
    SRV_DBG("%s", "__TEST_TAG_RESTORE_LADDER_RUNG4__\n");

    return true;
}

bool server_prompt_cache::install_draft_prefix(l2_install_job & job, int covered) {
    if (job.ctx_dft == nullptr || job.it->draft_groups.empty() || covered <= 0) {
        return false;
    }

    llama_memory_t mem_dft = llama_get_memory(job.ctx_dft);

    if (mem_dft == llama_get_memory(job.ctx)) {
        return true;   // one memory between the two: the draft is as deep as its target by construction
    }

    // the draft's list is window for window with the target's, so the windows the target kept name a prefix of it
    const int wsize  = job.it->groups[job.next - 1].key.n_window > 0 ? job.it->groups[job.next - 1].key.n_window : 1;
    const int n_win  = covered / wsize;
    const int n_ids  = (int) l2_list_ids_for(job.it->draft_groups, n_win);

    if (n_ids <= 0) {
        return false;
    }

    // the non-row half first and PARTIAL_ONLY, as the draft's stage in a whole install does: it empties the
    // sequence before the spans fill it
    llama_memory_seq_rm(mem_dft, job.seq_id, -1, -1);

    if (!job.it->data.drft.empty()) {
        const size_t size = job.it->data.drft.size();

        if (llama_state_seq_set_data_ext(job.ctx_dft, reinterpret_cast<const uint8_t *>(job.it->data.drft.data()),
                size, job.seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size) {
            llama_memory_seq_rm(mem_dft, job.seq_id, -1, -1);
            return false;
        }
    }

    if (job.rows_dft == nullptr || !job.rows_dft->started()) {
        llama_memory_seq_rm(mem_dft, job.seq_id, -1, -1);
        return false;
    }

    int installed = 0;

    while (installed < n_ids) {
        size_t            i = 0;
        cache_group_view  buf;
        std::string       why;

        // the stream was opened with the install, so its groups are read already; a group still on its way is
        // waited for here because the cut is over and the rest of the prompt needs this one
        if (!job.rows_dft->wait_ready(1000000)) {
            break;
        }
        if (!job.rows_dft->next(i, buf, why) || (int) i != installed) {
            break;
        }
        if (llama_state_seq_set_data_span(job.ctx_dft, buf.data(), buf.size(), job.seq_id) != buf.size()) {
            break;
        }

        installed++;
    }

    if (installed < n_ids) {
        // the mask matches the target's own rule: a draft that could not be built for the whole prefix is no
        // draft at all, rather than one that is a window short
        job.rows_dft->cancel();
        llama_memory_seq_rm(mem_dft, job.seq_id, -1, -1);
        SRV_WRN(" - L2: the draft's rows for the %d kept windows did not install (%d of %d) - the seat drafts "
                "nothing until this sequence is prefilled again\n", n_win, installed, n_ids);
        return false;
    }

    return true;
}

void server_prompt_cache::install_report_partial(l2_install_job & job) {
    const double t_ms = (ggml_time_us() - job.t_begin_us) / 1000.0;
    const int    n    = (int) job.it->prompt.n_tokens();

    SRV_WRN(" - L2: the restore of %d tokens stopped at the price of the prefill it replaces: %zu of %zu row "
            "groups landed (%.3f MiB of rows) in %.0f ms over %zu slices, so %d tokens stay in the sequence and the "
            "other %d are prefilled\n",
            n, job.next, job.it->groups.size(), job.bytes / (1024.0 * 1024.0), t_ms, job.slices,
            job.partial_tokens, n - job.partial_tokens);
    SRV_DBG("%s", "__TEST_TAG_POOL_RESTORE_PARTIAL__\n");
}

// what a finished install says about itself. The entry's data.main is the partial, and was marked so when unspill()
// read it: nothing may write it out as a whole state again
void server_prompt_cache::install_report(l2_install_job & job) {
    const double  t_ms      = (ggml_time_us() - job.t_begin_us) / 1000.0;
    const size_t  bytes_tail = job.it->data.tail.size();

    char src[96];

    if (job.n_fetched > 0) {
        snprintf(src, sizeof(src), ", read from %zu device%s%s", job.n_dev, job.n_dev == 1 ? "" : "s",
                 job.streamed ? " while the record's payload was" : "");
    } else {
        src[0] = '\0';
    }

    SRV_INF(" - L2: restored %7d tokens as %zu row group%s (%.3f MiB of rows) plus %.3f MiB of non-row state%s in %.0f ms\n",
            (int) job.it->prompt.n_tokens(), job.n_fetched, job.n_fetched == 1 ? "" : "s",
            job.bytes / (1024.0 * 1024.0), job.it->data.main.size() / (1024.0 * 1024.0), src, t_ms);
    note_restore_rate(job.it->prompt.n_tokens(), t_ms, job.it->from_peer);

    // [restore-price] what each device delivered, at what rate: the next restore of this record is priced with it
    if (job.streamed && job.rows != nullptr) {
        note_stream_read_rate(*job.rows, job.rows->wall_us() / 1000.0);
    }

    // the restore by phase, so a production log says where the time went without sampling the block device. The
    // disk and verify figures are summed over the reader threads, so on two devices they can add up to more than
    // the read took while the read overlapped the install
    if (job.n_fetched > 0) {
        SRV_INF(" - L2:   + phases: rows read %.0f ms (disk %.0f, verify %.0f), installed %.0f ms, "
                "record %.0f ms, total %.0f ms\n",
                job.streamed && job.rows != nullptr ? job.rows->wall_us() / 1000.0 : t_ms,
                job.rows != nullptr ? job.rows->disk_us() / 1000.0 : 0.0,
                job.rows != nullptr ? job.rows->verify_us() / 1000.0 : 0.0, job.install_us / 1000.0,
                (double) job.it->read_ms, (double) job.it->read_ms + t_ms);
    }

    // [restore-slice] the same install spread over passes of the loop: the `total` above is then the window the
    // install lived in rather than the time it held the loop, and this says how much of each it was
    if (job.slices > 1) {
        SRV_INF(" - L2:   + installed in %zu slices of the loop: %.0f ms of install work inside %.0f ms, the other "
                "seats decoding between them\n",
                job.slices, job.install_us / 1000.0, t_ms);
    }

    if (bytes_tail > 0) {
        SRV_INF(" - L2:   +%.3f MiB of tail rows past the last whole window, carried by the record itself\n",
                bytes_tail / (1024.0 * 1024.0));
    }

    if (job.n_skipped > 0) {
        SRV_INF(" - L2:   %zu of those windows held no rows of this conversation\n", job.n_skipped);
    }

    // [l2-wear] the record's rows and its partial went into a sequence: it has been read
    job.it->read_by_restore = true;
}

// [restore-slice] end a job that will never be claimed: its sequence goes back to empty - exactly as a failed
// install empties it, so nothing half-installed is left in the KV - and the entry it was holding is released
void server_prompt_cache::install_end(l2_install_job & job, bool rollback) {
    if (rollback && job.ctx != nullptr) {
        llama_memory_seq_rm(llama_get_memory(job.ctx), job.seq_id, -1, -1);

        if (job.ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(job.ctx_dft), job.seq_id, -1, -1);
        }
    }

    entry_release(*job.it);
}

// the seat's group cursor continues where this record's list ends, and the token cursor is set to match it: the two
// describe one written point, and a snapshot naming windows the loaded state does not have would write rows it does
// not own. Whole windows only, so the cursor is the list's length in tokens
void server_prompt_cache::install_seat_cursor(std::list<server_prompt_cache_state>::iterator it) {
    loaded_spill_path   = it->spill_path;
    loaded_groups       = it->groups;
    loaded_draft_groups = it->draft_groups;
    loaded_state        = true; // the seat's own state is replaced from here on, cursor included

    // [l2-wear] the record's bytes are in a sequence, so they bought a restore. Set on every install path - the
    // entry's own read, a staged one and the grouped one - so the figure never depends on which ran
    it->read_by_restore = true;

    // a record read from a peer's directory names that peer's groups: installed here, but never carried into a
    // record of ours
    // [shard] except under --cache-tier-peer-forward, where that peer stays the writer and the list is its groups
    if (it->from_peer && forward_of(it->prompt).empty()) {
        loaded_from_peer    = true;
        loaded_groups.clear();
        loaded_draft_groups.clear();
    }
}

// the entry has put its state into a sequence: it keeps standing as the index of the file its bytes came from, or
// it leaves with them
void server_prompt_cache::install_commit_entry(std::list<server_prompt_cache_state>::iterator it,
        server_prompt & prompt) {
    if (it->preamble && it->resident) {
        // the next new conversation needs the same state: the seat takes a copy, written into the buffers of the
        // prompt it held, and the entry stays resident
        prompt.assign(it->prompt);
        it->t_last_used = ggml_time_us();
        // [session-release] the reader shares it now; one the launch did not name is "*", which nothing releases
        static const std::string any_session = "*";
        entry_add_session(*it, session_next_set && !session_next.empty() ? session_next : any_session);
        return;
    }

    if (it->spilled()) {
        // the state moved into the slot; the file keeps standing for the conversation until a longer snapshot of
        // it is on disk. The entry stays as an index of that file: tokens for the prefix match, no RAM. The seat
        // takes the entry's prompt whole and the index is written into the buffers of the prompt the seat held
        std::swap(prompt, it->prompt);

        // the index lives as long as the file: what it keeps of the record is the hashes a match needs, and the
        // seat holds the tokens now
        server_prompt & stub = it->prompt;
        if (it->view_indexed()) {
            l2_state_view(*it);
        } else {
            // [index-view] a resident entry's list is not the index's: the record's hashes are the prompt's
            l2_state_view_of(*it, prompt.tokens);
        }
        stub.checkpoints.clear();
        // [lora-id] the index stands for the record, made under the entry's config: a cleared one read as base
        stub.lora         = prompt.lora;
        stub.pinned_n_tokens.clear();
        stub.preamble_pin = -1;
        stub.turn_start_n_tokens.clear();
        stub.deep_reuse   = false;
        stub.owner        = prompt.owner;
        stub.batch        = false;
        stub.t_unsaved_ms = 0;
        stub.n_system     = -1;
        stub.last_user_pos = -1;
        // [delta-durable] the file carries the record's id: a seat that takes the state for another conversation must
        // not take the id away from the index of the file that holds it. [delta-lazy] the index's record keeps the
        // lookup and not the seam or window the seat carries
        stub.delta        = l2_lazy_link(prompt.delta, &prompt.tokens);
        stub.sessions.clear();

        it->data        = {};
        it->resident    = false;
        it->t_last_used = ggml_time_us();

        // [trim] the restore is a use the next start must see as well
        if (!it->from_peer) {
            cache_vfs_mark_use(it->spill_path);
            it->t_use_mark = (int64_t) time(nullptr);
        }
    } else if (commit_lcp >= 0 && commit_lcp < (int) it->prompt.tokens.size() && it->prompt.delta &&
               it->prompt.delta->get()) {
        // [delta-c] another conversation shares this one's prefix: it takes a copy, and the entry, this conversation's
        // only copy, stays where its next turn finds it
        prompt.assign(it->prompt);
        it->t_last_used = ggml_time_us();
    } else {
        prompt = std::move(it->prompt);

        erase(it);
    }
}

void server_prompt_cache::commit_installed_entry(std::list<server_prompt_cache_state>::iterator it,
        server_prompt & prompt) {
    (it->resident && it->groups.empty() && !it->main_is_partial ? restores_ram : restores_disk)++;
    install_seat_cursor(it);
    install_commit_entry(it, prompt);
}

bool server_prompt_cache::install_groups(std::list<server_prompt_cache_state>::iterator it, llama_context * ctx,
        llama_context * ctx_dft, llama_seq_id seq_id, cache_pack_store::stream * pre) {
    if (ctx == nullptr || seq_id < 0) {
        return false;
    }

    cache_pack_store * rows = packs.get();

    if (it->from_peer) {
        rows = peer_store(false);
    }

    if (rows == nullptr) {
        return false;
    }

    // [l2-reserve] this install blocks the loop until it is done, so it may not wait on buffers other installs hold:
    // it reads through the reserve ring, made at startup outside the shared pool's cap, and never runs twice at once.
    // A read the caller started on the shared pool is dropped for it (at most a ring of groups read again)
    // TODO(l2-yield): make both blocking callers yield instead (server-context.cpp resume of a moved generation,
    // server-slot-sched.cpp restore when install_begin() declines); record: hands-off
    // fleet/windows/2026-12-24/results-darwin-leti-gate.md, section "Second owner: L2 restore read buffers"
    GGML_ASSERT(!reserve_busy && "install_groups() re-entered: there is one reserve ring");
    reserve_busy = true;
    struct reserve_guard {
        bool & busy;
        ~reserve_guard() { busy = false; }
    } reserve_hold{ reserve_busy };
    reserve_uses.fetch_add(1, std::memory_order_relaxed);

    // [ladder] a peer's view that is behind the record is read up first, as install_begin() does
    if (it->from_peer) {
        (void) rows_held_prefix(*it, rows);
    }

    std::unique_ptr<cache_pack_store::stream> pre_own;
    bool piecewise = false;
    if (!it->groups.empty()) {
        if (pre != nullptr && pre->started()) {
            pre->cancel();
        }
        pre = nullptr;
        pre_own = std::make_unique<cache_pack_store::stream>();
        begin_group_read(*it, it->groups, *pre_own, /*reserve =*/ true);
        if (pre_own->too_big()) {
            // [l2-reserve] a group written before rows were capped per group can be larger than the one reserve
            // buffer: the blocking install reads it through that buffer in pieces instead of rolling the
            // conversation back to a full prefill. One buffer, whatever the size of the group
            SRV_INF(" - L2: a row group of %zu MiB is larger than the %zu MiB reserve: the blocking install reads "
                    "it in pieces through the reserve\n",
                    pre_own->max_group_bytes() >> 20, reserve_pool->max_idle_bytes() >> 20);
            pre_own.reset();
            piecewise = true;
            n_reserve_oversize.fetch_add(1, std::memory_order_relaxed);
        }
        if (pre_own != nullptr && pre_own->started()) {
            pre = pre_own.get();
        }
    }

    // [restore-slice] with a slice budget the install is the staged machine, one slice per pass of the loop; this
    // call runs it to the end only in the corner where install_begin() declined. With no budget the install is
    // the release's own single call, unchanged from the body the release runs.
    if (install_slice_us > 0) {
        l2_install_job job;

        job.it         = it;
        job.ctx        = ctx;
        job.ctx_dft    = ctx_dft;
        job.seq_id     = seq_id;
        job.store      = rows;
        job.rows       = pre;
        job.streamed   = pre != nullptr && pre->started();
        job.reserve    = true;
        job.piecewise  = piecewise;
        job.draft_pieces = piecewise;
        job.t_begin_us = ggml_time_us();

        install_step(job, nullptr);

        if (job.no_draft) {
            loaded_no_draft = true;
        }

        // a cut install leaves a prefix in the sequence, and this caller can only take the whole record
        if (job.stage == L2_INSTALL_DONE && job.partial_tokens > 0) {
            llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
            if (ctx_dft != nullptr) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
            }
            return false;
        }

        return job.stage == L2_INSTALL_DONE;
    }

    server_prompt_cache_state & state = *it;

    // whether the rows are already being read, so this call installs each group as it lands rather than reading
    // them all first: the payload of a record and its rows are two files, and neither waits on the other
    const bool streamed = pre != nullptr && pre->started();

    const int64_t t_start = ggml_time_us();

    llama_memory_t mem = llama_get_memory(ctx);

    llama_memory_seq_rm(mem, seq_id, -1, -1);

    const auto rollback = [&](const std::string & why) {
        // nothing half-installed is left behind: a sequence that comes back from a record is either that
        // conversation or empty, and the caller prefills on false
        llama_memory_seq_rm(mem, seq_id, -1, -1);
        // [draft-state] and the draft goes with it. The seat prefills this conversation again from scratch, so a
        // draft KV left holding the conversation that had the seat before sits at positions this prompt does not
        // have: every speculative batch is rejected and the task runs at acceptance 0, which then sticks to the
        // seat for every task after it (measured in production: 93 tasks over 30 minutes). An empty draft sequence
        // tracks the target again from the next batch, so dropping it costs a re-warm and nothing else
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
            SRV_INF(" - L2: the restore failed: dropped the seat's draft KV for sequence %d\n", (int) seq_id);
        }
        SRV_WRN(" - L2: cannot restore %d tokens from %zu row groups: %s - the prompt will be processed in full\n",
                (int) state.prompt.n_tokens(), state.groups.size(), why.c_str());
    };

    // the state a span does not carry. for a pure attention model this is a handful of framing bytes and the
    // read is a no-op inside the cache; for a hybrid it is the recurrent state, which has no position to be a
    // group of
    if (!state.data.main.empty()) {
        const size_t size = state.data.main.size();
        const size_t n    = llama_state_seq_set_data_ext(ctx,
                reinterpret_cast<const uint8_t *>(state.data.main.data()), size, seq_id,
                LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (n != size) {
            rollback("the non-row state did not install");
            return false;
        }
    }

    size_t n_skipped = 0;

    for (const auto & g : state.groups) {
        if (g.hash_hi == 0 && g.hash_lo == 0) {
            // a window this conversation held no rows in - the list says "nothing here", and there is nothing
            // to fetch. it is not a gap: the positions are covered, they are just empty
            n_skipped++;
        }
    }

    size_t n_fetched = 0;
    size_t bytes     = 0;
    size_t n_dev     = 0;
    int64_t install_us = 0; // what the spans cost, for the phase line below

    if (streamed) {
        // each group is installed as its read and verify finish: by the time the record's payload is in, the ring's
        // first groups already are, and the rest arrive while the earlier ones install. A group that cannot be read
        // stops the stream at its turn, so nothing past the hole is installed and the rollback empties the sequence
        for (;;) {
            size_t            i = 0;
            cache_group_view  buf;
            std::string       why;

            if (!pre->next(i, buf, why)) {
                if (!why.empty()) {
                    pre->cancel();
                    rollback(why.c_str());

                    return false;
                }

                break;
            }

            const int64_t t_inst = ggml_time_us();
            const size_t  n_inst = llama_state_seq_set_data_span(ctx, buf.data(), buf.size(), seq_id);

            install_us += ggml_time_us() - t_inst;

            if (n_inst != buf.size()) {
                pre->cancel();
                rollback("a group of rows did not install");

                return false;
            }

            n_fetched++;
            bytes += buf.size();

            // [restore-slice] the delay the sliced machine takes per group too, so the flag-0 arm of the slice
            // test measures the one-call stall against a generating seat at test scale
            if (const int64_t delay = l2_install_test_delay_us()) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay));
            }
        }

        n_dev = pre->n_devices();
    } else if (piecewise) {
        // [l2-reserve] a group larger than the reserve: each group is read through the one reserve buffer in
        // pieces and installed as the span reader consumes them
        std::vector<int> devs;

        for (size_t i = 0; i < state.groups.size(); ++i) {
            const cache_group_id & g = state.groups[i];

            if (g.hash_hi == 0 && g.hash_lo == 0) {
                continue;
            }

            std::string why;
            int         dir = -1;

            if (!install_group_pieces(rows, g, ctx, seq_id, why, install_us, bytes, dir)) {
                rollback(why.c_str());

                return false;
            }

            n_fetched++;
            l2_add_dev(devs, dir);

            if (const int64_t delay = l2_install_test_delay_us()) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay));
            }
        }

        n_dev = devs.size();
    } else {
        // every group of the record in one call, for a caller that started no stream: the store looks up where each
        // lives and reads each pack file on several threads at once, directly into these buffers
        std::vector<cache_group_bytes> bufs;
        std::string                    err;

        n_dev = rows->read_many(state.groups, bufs, err);

        if (!err.empty()) {
            rollback(err.c_str());

            return false;
        }

        for (size_t i = 0; i < bufs.size(); ++i) {
            if (bufs[i].empty()) {
                continue;
            }

            const int64_t t_inst = ggml_time_us();
            const size_t  n_inst = llama_state_seq_set_data_span(ctx, bufs[i].data(), bufs[i].size(), seq_id);

            install_us += ggml_time_us() - t_inst;

            if (n_inst != bufs[i].size()) {
                rollback("a group of rows did not install");

                return false;
            }

            n_fetched++;
            bytes += bufs[i].size();

            bufs[i].release();

            if (const int64_t delay = l2_install_test_delay_us()) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay));
            }
        }
    }

    // the rows past the last whole window, which no group names and this record carries. A span like any
    // other, installed after the groups because it covers the positions after theirs
    const size_t bytes_tail = state.data.tail.size();

    if (bytes_tail > 0) {
        if (llama_state_seq_set_data_span(ctx, reinterpret_cast<const uint8_t *>(state.data.tail.data()),
                                          bytes_tail, seq_id) != bytes_tail) {
            rollback("the tail rows did not install");
            return false;
        }
    }

    // the draft's rows are its own sequence in its own context, and their own list. A failure here costs the
    // speculation a prefill, not the conversation: the target's state is in and stays
    size_t n_draft_fetched = 0;
    size_t bytes_draft     = 0;
    size_t n_dev_draft     = 0;
    const size_t bytes_drft_tail = state.drft_tail.size();

    if (!state.draft_groups.empty() || !state.data.drft.empty() || bytes_drft_tail > 0) {
        llama_memory_t mem_dft = ctx_dft != nullptr ? llama_get_memory(ctx_dft) : nullptr;

        const auto draft_rollback = [&](const std::string & why) {
            if (mem_dft != nullptr) {
                llama_memory_seq_rm(mem_dft, seq_id, -1, -1);
            }
            SRV_WRN(" - L2: cannot restore the draft of %d tokens from %zu row groups: %s - it will be prefilled again\n",
                    (int) state.prompt.n_tokens(), state.draft_groups.size(), why.c_str());
        };

        if (ctx_dft == nullptr) {
            draft_rollback("this server has no draft context");
        } else if (state.data.drft.empty()) {
            draft_rollback("the record carries no draft state to install the rows on");
        } else {
            const size_t size = state.data.drft.size();

            // [draft-reinstall] empty the draft's sequence before installing, as the target's install does above:
            // the partial state and the spans only ADD, so a draft still holding this conversation's rows - a
            // diverged reuse, a re-install of the same sequence - would keep both copies and price the next
            // resume at two cells per position
            llama_memory_seq_rm(mem_dft, seq_id, -1, -1);

            // PARTIAL_ONLY for the draft as for the target: the rows in its own sections are the rest
            if (llama_state_seq_set_data_ext(ctx_dft, reinterpret_cast<const uint8_t *>(state.data.drft.data()),
                    size, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != size) {
                draft_rollback("the non-row draft state did not install");
            } else {
                bool ok = true;

                if (piecewise) {
                    // [l2-reserve] the target's groups needed the reserve in pieces, so the draft's go the same way:
                    // nothing is read whole, and the shared pool is not touched
                    std::vector<int> devs;

                    for (size_t i = 0; ok && i < state.draft_groups.size(); ++i) {
                        const cache_group_id & g = state.draft_groups[i];

                        if (g.hash_hi == 0 && g.hash_lo == 0) {
                            continue;
                        }

                        std::string why;
                        int         dir = -1;
                        int64_t     dft_us = 0;

                        if (!install_group_pieces(rows, g, ctx_dft, seq_id, why, dft_us, bytes_draft, dir)) {
                            draft_rollback(why.c_str());
                            ok = false;
                            break;
                        }

                        n_draft_fetched++;
                        l2_add_dev(devs, dir);
                    }

                    n_dev_draft = devs.size();
                } else {
                    std::vector<cache_group_bytes> bufs_dft;
                    std::string                    err_dft;

                    n_dev_draft = rows->read_many(state.draft_groups, bufs_dft, err_dft);

                    if (!err_dft.empty()) {
                        draft_rollback(err_dft.c_str());
                        ok = false;
                    }

                    for (size_t i = 0; ok && i < bufs_dft.size(); ++i) {
                        if (bufs_dft[i].empty()) {
                            continue;
                        }

                        if (llama_state_seq_set_data_span(ctx_dft, bufs_dft[i].data(), bufs_dft[i].size(), seq_id)
                                != bufs_dft[i].size()) {
                            draft_rollback("a group of draft rows did not install");
                            ok = false;
                            break;
                        }

                        n_draft_fetched++;
                        bytes_draft += bufs_dft[i].size();

                        bufs_dft[i].release();
                    }
                }

                if (ok && bytes_drft_tail > 0 &&
                    llama_state_seq_set_data_span(ctx_dft, reinterpret_cast<const uint8_t *>(state.drft_tail.data()),
                            bytes_drft_tail, seq_id) != bytes_drft_tail) {
                    draft_rollback("the draft tail rows did not install");
                    ok = false;
                }

                if (ok && n_draft_fetched > 0) {
                    SRV_INF(" - L2:   + the draft came back as %zu row group%s (%.3f MiB), read from %zu device%s\n",
                            n_draft_fetched, n_draft_fetched == 1 ? "" : "s", bytes_draft / (1024.0 * 1024.0),
                            n_dev_draft, n_dev_draft == 1 ? "" : "s");
                }
            }
        }
    } else if (ctx_dft != nullptr) {
        // [draft-state] the record carries no draft material, so nothing above touched the draft: the seat's draft
        // KV may still hold the conversation that had the seat before, while the target has just been installed
        // from the record. Those cells sit at positions this conversation does not have, so every speculative batch
        // is rejected. Drop them, and draft nothing over the hole they leave until a prefill fills it
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
        SRV_INF(" - L2: the record carries no draft state: dropped the seat's draft KV for sequence %d\n", (int) seq_id);
        loaded_no_draft = true;
    }

    // a window named with no hash is one whose span held no rows when the record was written. For a cache of
    // per-token rows that is a hole where the conversation was, and the answer built over it is wrong rather than
    // short, so a record that names one cannot install. A sliding-window model's rows are never grouped (grouping
    // is refused for it) and a recurrent state resumes from a checkpoint, so neither reaches this check
    if (!state_recurrent) {
        size_t n_empty = 0;

        for (const auto & g : state.groups) {
            if (g.hash_hi == 0 && g.hash_lo == 0) {
                n_empty++;
            }
        }

        if (n_empty > 0) {
            rollback("the record names windows whose rows are not in the cache");
            return false;
        }
    }

    // the entry's data.main is the partial, and was marked so when unspill() read it: nothing may write it out
    // as a whole state again
    const double t_ms = (ggml_time_us() - t_start) / 1000.0;

    char src[96];

    if (n_fetched > 0) {
        snprintf(src, sizeof(src), ", read from %zu device%s%s", n_dev, n_dev == 1 ? "" : "s",
                 streamed ? " while the record's payload was" : "");
    } else {
        src[0] = '\0';
    }

    SRV_INF(" - L2: restored %7d tokens as %zu row group%s (%.3f MiB of rows) plus %.3f MiB of non-row state%s in %.0f ms\n",
            (int) state.prompt.n_tokens(), n_fetched, n_fetched == 1 ? "" : "s", bytes / (1024.0 * 1024.0),
            state.data.main.size() / (1024.0 * 1024.0), src, t_ms);
    note_restore_rate(state.prompt.n_tokens(), t_ms, state.from_peer);

    // [restore-price] what each device delivered, at what rate: the next restore of this record is priced with it
    if (streamed && pre != nullptr) {
        note_stream_read_rate(*pre, pre->wall_us() / 1000.0);
    }

    // the restore by phase, so a production log says where the time went without sampling the block device. The
    // disk and verify figures are summed over the reader threads, so on two devices they can add up to more than
    // the read took while the read overlapped the install
    if (n_fetched > 0) {
        SRV_INF(" - L2:   + phases: rows read %.0f ms (disk %.0f, verify %.0f), installed %.0f ms, "
                "record %.0f ms, total %.0f ms\n",
                streamed ? pre->wall_us() / 1000.0 : t_ms, pre != nullptr ? pre->disk_us() / 1000.0 : 0.0,
                pre != nullptr ? pre->verify_us() / 1000.0 : 0.0, install_us / 1000.0,
                (double) state.read_ms, (double) state.read_ms + t_ms);
    }

    if (bytes_tail > 0) {
        SRV_INF(" - L2:   +%.3f MiB of tail rows past the last whole window, carried by the record itself\n",
                bytes_tail / (1024.0 * 1024.0));
    }

    if (n_skipped > 0) {
        SRV_INF(" - L2:   %zu of those windows held no rows of this conversation\n", n_skipped);
    }

    // [l2-wear] the record's rows and its partial went into a sequence: it has been read
    state.read_by_restore = true;

    // [spill-cost] a grouped restore is a read-rate sample: the record's own read plus this install, over the bytes
    // the restore took in (its payload and its rows). The worth gate prices the write's round trip with it
    spill_cost_saw_read(bytes_to_restore(state), (double) state.read_ms + t_ms);

    return true;
}

uint64_t server_prompt_cache::install_begin(std::list<server_prompt_cache_state>::iterator it,
        llama_context * ctx, llama_context * ctx_dft, llama_seq_id seq_id, int lcp_best,
        std::unique_ptr<cache_pack_store::stream> rows) {
    cache_pack_store * store = it->from_peer ? peer_store(false) : packs.get();

    if (ctx == nullptr || seq_id < 0 || store == nullptr) {
        return 0;
    }

    auto job = std::make_unique<l2_install_job>();

    job->key        = install_key_bit | ++install_seq;
    job->session     = session_next;
    job->session_set = session_next_set;
    job->it         = it;
    job->ctx        = ctx;
    job->ctx_dft    = ctx_dft;
    job->seq_id     = seq_id;
    job->lcp_best   = lcp_best;
    job->t_begin_us = ggml_time_us();
    job->rows_own   = std::move(rows);

    // [ladder] a group no store holds: the peer's view is refreshed first (it may only be behind the peer), and what
    // is still missing cuts the restore to the whole windows before it - rung 4, never a full prefill
    const size_t held = rows_held_prefix(*it, store);
    if (held < it->groups.size()) {
        const cache_group_id & miss = it->groups[held];
        const int              wsz  = miss.key.n_window > 0 ? miss.key.n_window : 1;
        const size_t           keep = l2_list_ids_for(it->groups, miss.key.pos_lo / wsz);

        if (keep == 0 || it->prompt.tokens.has_media()) {
            SRV_WRN(" - L2: [ladder] row group %s is missing and nothing before it can be kept - rung 5, the prompt "
                    "is processed in full\n", miss.key.to_string().c_str());
            return 0;
        }
        // a hybrid model resumes the cut only from a checkpoint at or below it: without one the rows before it are
        // read for nothing and the prompt is prefilled anyway (lu2 23:36:44, 132 groups read, then a prefill)
        if (state_recurrent) {
            const bool any = std::any_of(it->prompt.checkpoints.begin(), it->prompt.checkpoints.end(),
                [&](const std::shared_ptr<const common_prompt_checkpoint> & c) {
                    return c && c->n_tokens > 0 && c->n_tokens <= miss.key.pos_lo && c->has_tgt();
                }) || std::any_of(it->spilled_checkpoints.begin(), it->spilled_checkpoints.end(),
                [&](const common_prompt_checkpoint & c) { return c.n_tokens > 0 && c.n_tokens <= miss.key.pos_lo; });
            if (!any) {
                SRV_WRN(" - L2: [ladder] row group %s is missing and the record holds no checkpoint at or below it - "
                        "rung 5, the prompt is processed in full\n", miss.key.to_string().c_str());
                return 0;
            }
        }

        job->n_limit = keep;
        if (job->rows_own != nullptr) {
            job->rows_own->cancel();
            job->rows_own.reset();
        }
        SRV_WRN(" - L2: [ladder] row group %s is missing: rung 4, the restore reads the %zu row groups before it "
                "and prefills the rest\n", miss.key.to_string().c_str(), keep);
    }

    if ((job->rows_own == nullptr || !job->rows_own->started()) && job->n_limit == 0) {
        if (auto pf = take_row_prefetch(*it)) {
            job->rows_own = std::move(pf);
        }
    }

    // [l2-ring] no read started by the caller: start one, so the install never reads the whole record into memory
    if ((job->rows_own == nullptr || !job->rows_own->started()) && !it->groups.empty()) {
        auto s = std::make_unique<cache_pack_store::stream>();
        if (job->n_limit > 0) {
            const std::vector<cache_group_id> head(it->groups.begin(), it->groups.begin() + (ptrdiff_t) job->n_limit);
            begin_group_read(*it, head, *s);
        } else {
            begin_group_read(*it, it->groups, *s);
        }
        if (s->started()) {
            job->rows_own = std::move(s);
        }
    }
    if (job->n_limit > 0 && job->rows_own == nullptr) {
        return 0;   // rung 4 needs the streamed shape: the whole-record reads would fail on the hole again
    }
    job->rows       = job->rows_own.get();
    job->streamed   = job->rows != nullptr && job->rows->started();
    job->store      = store;
    job->watch      = watch_next;
    if (job->watch) {
        job->watch->restoring(it->from_peer ? 3 : 2, 0, (int64_t) it->prompt.n_tokens());
    }

    // [restore-slice] what the install will claim on each side. A window named with a zero hash holds no rows
    // and takes no cells; everything else in the record's span does, the tail past the last whole window
    // included - which is why the claim starts from the token count and only subtracts the empty windows
    // A window in several ids is empty only when every one of them is
    const auto claim_of = [](const server_prompt_cache_state & st,
                             const std::vector<cache_group_id> & groups) -> size_t {
        size_t empty = 0;
        for (size_t i = 0; i < groups.size();) {
            size_t j        = i;
            bool   has_rows = false;
            for (; j < groups.size() && groups[j].key.pos_lo == groups[i].key.pos_lo; ++j) {
                has_rows |= groups[j].hash_hi != 0 || groups[j].hash_lo != 0;
            }
            if (!has_rows) {
                empty += (size_t) std::max(0, groups[i].key.n_window);
            }
            i = j;
        }
        const size_t n = (size_t) std::max(0, (int) st.prompt.n_tokens());
        return n > empty ? n - empty : 0;
    };

    job->claim_tgt = claim_of(*it, it->groups);
    if (ctx_dft != nullptr && !it->draft_groups.empty()) {
        job->claim_dft = claim_of(*it, it->draft_groups);
    }

    // [restore-priced-exit] the install is given the price of the prefill it replaces: an install that outlasts
    // that has already cost more than prefilling the conversation again, so it is cut there with the groups that
    // landed kept (see install_partial_commit). No measured prompt rate, no price, and the install runs whole
    const double us_per_token = restore_priced_exit && restore_price_us_per_token ? restore_price_us_per_token() : 0.0;
    if (us_per_token > 0.0) {
        const int64_t est_ms = (int64_t) ((double) std::max(0, (int) it->prompt.n_tokens()) * us_per_token / 1000.0);
        int64_t bound_ms = est_ms > 0 ? est_ms : 1;
        if (restore_price_cap_ms > 0) {
            bound_ms = std::min(bound_ms, restore_price_cap_ms);
        }
        job->priced_deadline_ms = ggml_time_ms() + bound_ms;
    }

    // the draft's rows start being read now rather than at the slice that reaches them, so the last part of the
    // install is not one blocking read of a whole draft. Its failure costs speculation, never the conversation, and
    // the read costs nothing while the target's rows are still going in
    if (!it->draft_groups.empty()) {
        auto s = std::make_unique<cache_pack_store::stream>();

        if (job->n_limit > 0) {
            const int    wsz = it->groups[0].key.n_window > 0 ? it->groups[0].key.n_window : 1;
            const size_t n_d = l2_list_ids_for(it->draft_groups,
                    it->groups[job->n_limit].key.pos_lo / wsz);
            const std::vector<cache_group_id> head(it->draft_groups.begin(),
                                                   it->draft_groups.begin() + (ptrdiff_t) std::min(n_d, it->draft_groups.size()));
            begin_group_read(*it, head, *s);
        } else {
            begin_group_read(*it, it->draft_groups, *s);
        }

        job->rows_dft = std::move(s);
    }

    // for as long as the job lives the entry may not leave the list, be spilled or shed its draft half: `loading` is
    // the hold the cache already uses for exactly this, and an erase() that finds it marks the entry dropped
    entry_hold(*it);

    const uint64_t key = job->key;

    if (install_live.empty()) {
        install_last_us = 0;   // [install-share] the first slice measures no pass: the loop was not installing
    }

    install_live.push_back(std::move(job));

    return key;
}

bool server_prompt_cache::install_job(uint64_t key, llama_seq_id * seq_id) const {
    if ((key & install_key_bit) == 0) {
        return false;
    }

    for (const auto & job : install_live) {
        if (job->key == key) {
            if (seq_id != nullptr) {
                *seq_id = job->seq_id;
            }
            return true;
        }
    }

    return false;
}

// an install this key names has reached its end, so the task waiting for it may be handed a seat and claim it. The
// job outlives its end until that claim, and the stage is the only thing that says which side of it the job is on
// test only: the claim of a failed install that asks again is held back by LLAMA_SERVER_TEST_RETRY_CLAIM_DELAY_MS
static bool l2_retry_claim_held(const server_prompt_cache::l2_install_job & job) {
    const int64_t d = l2_install_test_retry_claim_delay_ms();
    return d > 0 && job.stage == L2_INSTALL_FAILED && job.ladder_retry && ggml_time_ms() < job.failed_ms + d;
}

bool server_prompt_cache::install_ready(uint64_t key) const {
    for (const auto & job : install_live) {
        if (job->key == key) {
            return job->stage == L2_INSTALL_DONE || (job->stage == L2_INSTALL_FAILED && !l2_retry_claim_held(*job));
        }
    }

    // no such install: it was ended (a teardown, a seat lost, a cancel) and will not come back
    return true;
}

// [restore-slice] the cells the installs in flight still mean to fill. Each job's claim less what its sequence
// already holds physically - llama_memory_seq_n_cells grows as the spans go in, so the reservation shrinks by
// itself and there is no per-span counter to drift. A job whose sequence holds more than the claim (the seat's
// previous conversation, until the partial read empties it in the first slice) reserves nothing beyond it: the
// cells come back to the pool with that read and the spans take them from the grant. Done and failed jobs hold
// nothing - their sequence is committed or rolled back - except a failed job its task asks again, which holds its
// claim until that claim. Every end path (claim, give up, seat lost, cancel, teardown) erases the job from the
// list, which is the release
size_t server_prompt_cache::install_reserved_cells(size_t * tgt, size_t * dft) const {
    size_t reserved = 0;
    size_t sum_t    = 0;
    size_t sum_d    = 0;

    for (const auto & job : install_live) {
        // [ladder] a failed job its task asks again keeps the room it was granted until that claim: released at the
        // failure, it goes to another restore, and the retry installs into the cells that restore still needs
        if (job->stage == L2_INSTALL_DONE || (job->stage == L2_INSTALL_FAILED && !job->ladder_retry)) {
            continue;
        }

        const auto held = [](llama_context * ctx, llama_seq_id seq_id) -> size_t {
            if (ctx == nullptr) {
                return 0;
            }
            const int64_t n = llama_memory_seq_n_cells(llama_get_memory(ctx), seq_id);
            return n > 0 ? (size_t) n : 0;
        };

        const size_t hold_t = held(job->ctx, job->seq_id);
        const size_t hold_d = held(job->ctx_dft, job->seq_id);

        const size_t need_t = job->claim_tgt > hold_t ? job->claim_tgt - hold_t : 0;
        const size_t need_d = job->claim_dft > hold_d ? job->claim_dft - hold_d : 0;

        // the pool answers free cells as the min of the two sides, so holding the larger remainder back is the
        // conservative answer for both: neither side's consumers can reach the cells its install still wants
        reserved += std::max(need_t, need_d);
        sum_t    += need_t;
        sum_d    += need_d;
    }

    if (tgt != nullptr) {
        *tgt = sum_t;
    }
    if (dft != nullptr) {
        *dft = sum_d;
    }

    return reserved;
}

void server_prompt_cache::install_slices(int64_t budget_us,
        const std::function<bool(llama_seq_id)> & seat_ok,
        const std::function<void(llama_seq_id)> & forget) {
    const int64_t t_now = ggml_time_us();
    // [install-share] the loop's pass since the last slices: a pass that ran long (other seats prefilling) lets the
    // installs take that share of it, so an install advances with wall time and not with the number of passes
    const int64_t pass_us = install_last_us > 0 ? t_now - install_last_us : 0;
    install_last_us = t_now;

    if (install_live.empty()) {
        return;
    }

    if (install_share_pct > 0 && pass_us > 0) {
        budget_us = std::max<int64_t>(budget_us, std::min<int64_t>(pass_us, 10 * 1000 * 1000) * install_share_pct / 100);
    }

    const int64_t deadline = t_now + std::max<int64_t>(budget_us, 0);

    for (size_t i = 0; i < install_live.size();) {
        l2_install_job & job = *install_live[i];

        if (!seat_ok(job.seq_id)) {
            // [restore-slice] the sequence this install was filling is no longer its seat's, so nothing may be
            // installed into it. The server rolls the sequence back only while it is still the one this job
            // started: an id that has changed hands would lose somebody else's conversation
            SRV_WRN(" - L2: the restore of %zu tokens is stopped: sequence %d is no longer the seat's\n",
                    job.it->prompt.n_tokens(), (int) job.seq_id);

            forget(job.seq_id);

            // the server emptied the sequence; the hold on the record is this job's to release, and it must go
            // whatever happened to the seat - an entry left `loading` is one no picker may take, spill or degrade
            // ever again
            install_end(job, /*rollback*/ false);

            install_live.erase(install_live.begin() + i);
            install_done++;   // the task waiting for it relaunches from the top: a wake of its own
            continue;
        }

        if (task_waiting && !task_waiting(job.key)) {
            // the task that asked for this restore is gone - cancelled, or handed another seat. Its sequence goes
            // back to empty, the record still stands for the conversation, and the next request restores it again
            SRV_WRN(" - L2: the restore of %zu tokens is dropped: no task is waiting for it any more - seat of "
                    "sequence %d released\n", job.it->prompt.n_tokens(), (int) job.seq_id);

            // seat_ok passed, so the seat is still this job's: empty it and hand it back. Left marked as installing,
            // no picker chooses it again and the deferred queue waits for a seat that never frees
            static const bool test_leak_seat = std::getenv("LLAMA_SERVER_TEST_LEAK_DROPPED_SEAT") != nullptr;
            if (test_leak_seat) {
                // test only: the seat stays marked, the stall /health has to report
                install_end(job, true);
                install_live.erase(install_live.begin() + i);
                continue;
            }

            forget(job.seq_id);

            install_end(job, /*rollback*/ false);

            if (task_cancelled && task_cancelled(job.key)) {
                install_cancelled_total++;
            } else {
                install_dropped_total++;
            }
            install_live.erase(install_live.begin() + i);
            install_done++;   // the freed seat is a wake for one deferred task
            continue;
        }

        if (job.stage == L2_INSTALL_DONE || job.stage == L2_INSTALL_FAILED) {
            // finished, waiting to be claimed by the task that asked for it
            if (l2_install_test_retry_claim_delay_ms() > 0 && job.stage == L2_INSTALL_FAILED && job.ladder_retry &&
                !job.retry_woken && !l2_retry_claim_held(job)) {
                job.retry_woken = true;
                install_done++;
            }
            i++;
            continue;
        }

        if (ggml_time_us() >= deadline) {
            // this pass spent its budget on the installs before it. The loop decodes and comes back
            i++;
            continue;
        }

        install_step(job, &deadline);
        job.slices++;

        // [restore-priced-exit] the install has outlasted the prefill it replaces, or has stopped landing groups:
        // cut it where its row groups stand. What landed stays in the sequence and the seat prefills only the rest;
        // with nothing landed there is nothing to keep and the sequence goes back to empty as a failed install has
        // always left it. The stall count is the backstop: a job whose price could not be computed - no prompt rate
        // measured yet - still ends, just on passes rather than on the clock
        if (restore_priced_exit && job.stage == L2_INSTALL_ROWS) {
            if (job.next == job.last_next) {
                job.stall_passes++;
            } else {
                job.stall_passes = 0;
            }
            job.last_next = job.next;

            const bool priced_out = job.priced_deadline_ms != 0 && ggml_time_ms() >= job.priced_deadline_ms;
            const bool stalled    = job.stall_passes >= install_stall_passes;

            // only a shape that can be cut here: a prefix of the record's own row groups, nothing above it. A
            // recurrent state or a media prompt keeps the install whole, as it always ran
            if ((priced_out || stalled) && job.next > 0 && install_covered_tokens(job) > 0) {
                install_partial_commit(job);
            }
        }

        if (job.watch) {
            // groups in, as tokens of the record: a progress figure, not a cell count
            const int64_t n = job.watch->total.load(std::memory_order_relaxed);
            const size_t  g = job.it->groups.size();
            const int64_t d = job.stage == L2_INSTALL_DONE ? n : g > 0 ? (int64_t) (n * std::min(job.next, g) / g) : 0;
            job.watch->done.store(d, std::memory_order_relaxed);
        }

        if (job.stage == L2_INSTALL_DONE || job.stage == L2_INSTALL_FAILED) {
            install_done++;
        }

        i++;
    }
}

void server_prompt_cache::install_give_up(uint64_t key) {
    for (size_t i = 0; i < install_live.size(); ++i) {
        if (install_live[i]->key != key) {
            continue;
        }

        // the seat this install was filling is no longer the task's, so what went into it is not a conversation
        // anybody is waiting for: it goes back to empty and the task prefills
        install_end(*install_live[i], /*rollback*/ true);

        install_live.erase(install_live.begin() + i);

        return;
    }
}

int server_prompt_cache::install_claim(uint64_t key, server_prompt & prompt, llama_context * ctx_dft) {
    for (size_t i = 0; i < install_live.size(); ++i) {
        if (install_live[i]->key != key) {
            continue;
        }

        l2_install_job & job = *install_live[i];

        // the queue hands the task back only once its install ended; a pop that beat it (its seat came free, a
        // deadline passed) installs what the slices left, on the loop's own budget, and asks to wait again
        if (job.stage != L2_INSTALL_DONE && job.stage != L2_INSTALL_FAILED) {
            const int64_t deadline = ggml_time_us() + std::max<int64_t>(install_slice_us, 0);

            install_step(job, install_slice_us > 0 ? &deadline : nullptr);
            job.slices++;

            if (job.stage != L2_INSTALL_DONE && job.stage != L2_INSTALL_FAILED) {
                return 0;
            }

            // an install this claim finished is the claimer's own wait ending, so it needs no wake - and
            // install_done is not touched, because it counts the installs the loop ended, not this one
        }

        if (job.stage == L2_INSTALL_FAILED && l2_retry_claim_held(job)) {
            return 0;
        }

        if (job.stage == L2_INSTALL_FAILED) {
            install_end(job, false);   // the machine rolled the sequence back when it failed

            // [ladder] the entry goes back to the stub it was before the read, so the next read is asked for the
            // depth of the cut and brings the checkpoint below it. The file is still there to read it from
            const bool retry = job.ladder_retry && !job.it->writing && job.it->spilled();
            if (retry) {
                server_prompt_cache_state & st = *job.it;
                st.data            = server_prompt_data();
                st.drft_tail       = common_state_buf();
                st.resident        = false;
                st.main_is_partial = false;
                st.prompt.checkpoints.remove_if([](const std::shared_ptr<const common_prompt_checkpoint> & c) {
                    return c && !c->data_tgt.empty();
                });
            }

            install_live.erase(install_live.begin() + i);

            return retry ? -2 : -1;
        }

        // what committing does to the entry has to be read before committing does it
        const size_t n_tokens     = job.it->prompt.n_tokens();
        const bool   draft_hollow = job.it->data.drft.empty() && job.it->draft_groups.empty()
                                    && job.it->drft_tail.empty();

        if (job.partial_tokens > 0) {
            // [restore-priced-exit] the install was cut at the price of the prefill it was saving: the seat gets
            // the record's own prompt as far as the sequence holds it and prefills the rest. The entry is NOT
            // consumed - a record the seat restored part of still stands for the whole conversation, so the next
            // turn may bring the rest back - and the draft is dropped, since the seat drafts nothing over a hole
            server_prompt head = job.it->prompt.clone();

            l2_prompt_trim_to(head, job.partial_tokens);
            prompt.assign(head);

            if (job.ctx_dft != nullptr && !job.draft_prefix_ok) {
                llama_memory_seq_rm(llama_get_memory(job.ctx_dft), job.seq_id, -1, -1);
            }
            // [draft-state] a draft that could not be built for the kept prefix is dropped and this seat drafts
            // nothing until the sequence is prefilled again - never a draft that is a window short of its target
            loaded_no_draft = !job.draft_prefix_ok;

            loaded_spill_path = job.it->spill_path;
            loaded_groups.assign(job.it->groups.begin(), job.it->groups.begin() + (ptrdiff_t) job.next);
            loaded_draft_groups.clear();
            if (job.draft_prefix_ok) {
                const int    wsize = job.it->groups[job.next - 1].key.n_window > 0
                                         ? job.it->groups[job.next - 1].key.n_window : 1;
                const size_t n_ids = l2_list_ids_for(job.it->draft_groups, job.partial_tokens / wsize);

                loaded_draft_groups.assign(job.it->draft_groups.begin(), job.it->draft_groups.begin() + (ptrdiff_t) n_ids);
            }
            loaded_state = true;

            // a peer's rows are the peer's: a seat's write cursor names its own windows only
            loaded_from_peer = job.it->from_peer && forward_of(job.it->prompt).empty();
            if (loaded_from_peer) {
                loaded_groups.clear();
            }

            (job.it->resident && job.it->groups.empty() && !job.it->main_is_partial ? restores_ram : restores_disk)++;
            restores_partial++;

            entry_release(*job.it);

            install_live.erase(install_live.begin() + i);

            return 1;
        }

        if (job.no_draft) {
            loaded_no_draft = true;
        }

        // the hold goes first: committing may erase the entry, and a flag inside it cannot be cleared afterwards
        entry_release(*job.it);

        {
            const std::string prev_session     = session_next;
            const bool        prev_session_set = session_next_set;
            session_next     = job.session;
            session_next_set = job.session_set;
            commit_installed_entry(job.it, prompt);
            session_next     = prev_session;
            session_next_set = prev_session_set;
        }

        // the job is freed by the erase below
        const int lcp_best = job.lcp_best;

        install_live.erase(install_live.begin() + i);

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
        if (ctx_dft != nullptr && (size_t) lcp_best == n_tokens && draft_hollow) {
            // a draft task whose whole prompt is in the cache and whose record carries no draft state at all: this
            // is the shape that ran at acceptance 0 for the life of the seat, and the tag is what the test asserts
            // on, so the check does not depend on the drafting thresholds
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        return 1;
    }

    // no such install: it was ended (a teardown, a seat lost) and will not come back
    return -1;
}

bool server_prompt_cache::install_working() const {
    for (const auto & job : install_live) {
        if (job->stage != L2_INSTALL_DONE && job->stage != L2_INSTALL_FAILED) {
            return true;
        }
    }
    return false;
}

size_t server_prompt_cache::poll_installs() {
    const size_t n = install_done;

    install_done = 0;

    // test only: an install's landing posts no wake, the missed wake the idle rescan is there for
    static const bool test_drop_wake = std::getenv("LLAMA_SERVER_TEST_DROP_INSTALL_WAKE") != nullptr;
    if (test_drop_wake) {
        return 0;
    }

    return n;
}

void server_prompt_cache::install_abort_all() {
    if (install_live.empty()) {
        return;
    }

    SRV_INF(" - L2: ending %zu install%s in flight\n", install_live.size(), install_live.size() == 1 ? "" : "s");

    for (auto & job : install_live) {
        if (job->stage != L2_INSTALL_DONE && job->stage != L2_INSTALL_FAILED) {
            // a half-installed sequence must not outlive the install that was filling it, and nothing may be
            // installed into a context that is about to go away
            llama_memory_seq_rm(llama_get_memory(job->ctx), job->seq_id, -1, -1);

            if (job->ctx_dft != nullptr) {
                llama_memory_seq_rm(llama_get_memory(job->ctx_dft), job->seq_id, -1, -1);
            }
        }

        entry_release(*job->it);
    }

    install_live.clear();
}

// remove LEGACY "l2-<pid>-<seq>.spill" scratch files left behind by processes that are no longer
// running: those were process-local and unreadable by anyone else, so an orphan was pure waste. Files
// written by this version are named "l2p-", are meant to outlive their writer, and are never swept here
void server_prompt_cache::sweep_orphans() {
    if (disk_dir.empty()) {
        return;
    }

    std::error_code ec;
    for (const auto & dir : own_dirs()) {
    for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            break;
        }

        const std::string name = entry.path().filename().string();
        if (name.rfind("l2-", 0) != 0 || name.size() < 4 || entry.path().extension() != ".spill") {
            continue;
        }

        // l2-<pid>-<seq>.spill  ("l2p-" does not match the "l2-" test above)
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

#if defined(__unix__) || defined(__APPLE__)
        // kill(pid, 0) succeeds only while that pid exists
        if (::kill((pid_t) pid, 0) == 0) {
            continue; // another live server owns it
        }
#endif

        SRV_WRN(" - L2: removing orphaned spill file %s\n", entry.path().c_str());
        unlink_own(entry.path().string(), "a legacy scratch file");
    }
    }
}

// [dir-caps] a path is in a directory when the directory, without its trailing separators, is followed by one or
// more separators and a name: the forms dir + "/" + name and a listing of "dir/" both match
static bool l2_path_in_dir(const std::string & path, const std::string & dir) {
    size_t n = dir.size();
    while (n > 1 && dir[n - 1] == '/') {
        n--;
    }
    if (path.size() <= n || path.compare(0, n, dir, 0, n) != 0 || path[n] != '/') {
        return false;
    }
    size_t k = n;
    while (k < path.size() && path[k] == '/') {
        k++;
    }
    return k < path.size() && path.find('/', k) == std::string::npos;
}

size_t server_prompt_cache::dir_of(const std::string & path) const {
    for (size_t d = 0; d < disk_dirs.size(); ++d) {
        if (l2_path_in_dir(path, disk_dirs[d])) {
            return d;
        }
    }
    return disk_dirs.size();
}

void server_prompt_cache::dir_usage(std::vector<uint64_t> & out) {
    const size_t n = disk_dirs.size();

    out.assign(n, 0);

    // one file, one charge, as in disk_size(): two entries naming one path count once
    dir_seen_.clear();
    for (const auto & state : states) {
        if (state.spilled() && !state.from_peer) {
            dir_seen_.emplace_back(&state.spill_path, state.spill_bytes);
        }
    }
    std::sort(dir_seen_.begin(), dir_seen_.end(), [](const auto & a, const auto & b) { return *a.first < *b.first; });
    for (size_t i = 0; i < dir_seen_.size(); ++i) {
        if (i > 0 && *dir_seen_[i].first == *dir_seen_[i - 1].first) {
            continue;
        }
        const size_t d = dir_of(*dir_seen_[i].first);
        if (d < n) {
            out[d] += dir_seen_[i].second;
        }
    }

    if (packs) {
        packs->add_bytes_by_dir(out);
    }
    if (packs_ckpt) {
        packs_ckpt->add_bytes_by_dir(out);
    }
    for (size_t d = 0; d < n && d < foreign_dir_.size(); ++d) {
        out[d] += foreign_dir_[d];
    }
}

void server_prompt_cache::publish_dir_room() {
    if (dir_caps.empty() || dir_caps.size() != disk_dirs.size()) {
        return;
    }

    dir_usage(dir_used_);
    dir_room_.resize(dir_caps.size());

    size_t best = dir_caps.size();
    for (size_t d = 0; d < dir_caps.size(); ++d) {
        if (dir_caps[d] == 0) {
            dir_room_[d] = cache_pack_store::ROOM_READ_ONLY;
            continue;
        }
        dir_room_[d] = (int64_t) dir_caps[d] - (int64_t) dir_used_[d];
        if (best == dir_caps.size() || dir_room_[d] > dir_room_[best]) {
            best = d;
        }
    }

    if (packs) {
        packs->set_dir_room(dir_room_);
    }
    if (packs_ckpt) {
        packs_ckpt->set_dir_room(dir_room_);
    }
    if (best < dir_caps.size()) {
        ingest_dir.store(best);
    }
}

bool server_prompt_cache::entry_on_dir(const server_prompt_cache_state & state, size_t d) const {
    if (d < disk_dirs.size() && l2_path_in_dir(state.spill_path, disk_dirs[d])) {
        return true;
    }
    if (packs && (packs->any_in_dir(state.groups, d) || packs->any_in_dir(state.draft_groups, d) ||
                  packs->any_in_dir(state.wt_trail, d))) {
        return true;
    }
    if (packs_ckpt && (packs_ckpt->any_in_dir(state.ckpt_groups, d) || packs_ckpt->any_in_dir(state.spilled_ckpt_named, d) ||
                       packs_ckpt->any_in_dir(state.ckpt_trail, d))) {
        return true;
    }
    return false;
}

void server_prompt_cache::trim_dirs() {
    if (shutdown_flush || shutdown_keep) {
        return;
    }
    for (size_t d = 0; d < dir_caps.size(); ++d) {
        if (dir_caps[d] == 0) {
            continue; // read-only: no cap of its own, its entries go under the total budget and as they go stale
        }

        dir_usage(dir_used_);

        if (dir_used_[d] <= dir_caps[d]) {
            continue;
        }

        // dead rows first, as in trim_disk(): a punch gives bytes back without losing a conversation
        if (reclaim_packs() > 0) {
            dir_usage(dir_used_);
        }
        if (reclaim_deferred_) {
            return;
        }

        const bool hard = trim_accrue();

        while (dir_used_[d] > dir_caps[d]) {
            if (!hard && trim_bytes_per_min > 0 && trim_allow <= 0.0) {
                return;
            }

            auto it = lru_find(states, [this, d, hard](const server_prompt_cache_state & st) {
                return trim_candidate(st, hard) && entry_on_dir(st, d);
            });

            if (it == states.end()) {
                break;
            }

            if (refresh_use(*it)) {
                continue;
            }

            const uint64_t before = dir_used_[d];
            const size_t   bytes  = it->spill_bytes;

            SRV_WRN(" - L2: device %zu (%s) is over its cap (%.3f / %.3f GiB), removing its oldest spilled entry\n",
                    d + 1, disk_dirs[d].c_str(), dir_used_[d] / (1024.0 * 1024.0 * 1024.0),
                    dir_caps[d] / (1024.0 * 1024.0 * 1024.0));

            erase(it);
            reclaim_packs();

            if (reclaim_deferred_) {
                trim_allow -= (double) bytes;
                return;
            }

            dir_usage(dir_used_);
            trim_allow -= (double) std::max<uint64_t>(bytes, before > dir_used_[d] ? before - dir_used_[d] : 0);
        }
    }
}

// the directories this replica writes: the pool's, or the one --slot-save-path names when there is no pool
std::vector<std::string> server_prompt_cache::own_dirs() const {
    if (disk_dirs.empty()) {
        return { disk_dir };
    }
    return disk_dirs;
}

// [media-embd] the chunk keys a record's header names: the header carries the prompt's tokens, whose media chunks
// are the images the record covers. The rows of those images are not evicted while the record is there
bool server_prompt_cache::record_row_keys(const std::string & path, std::vector<std::string> & keys) const {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    l2_spill_index_entry idx;
    if (!l2_read_header(f, path, /*has_mtmd*/ true, &idx, nullptr, nullptr, /*lazy_delta*/ false) || idx.tokens.empty()) {
        return false;
    }
    for (const auto & [i, ref] : idx.tokens.media_chunks()) {
        if (!ref.key_empty()) {
            const std::string hex = server_embd_store_key_hex(ref.key);
            if (!hex.empty()) {
                keys.push_back(hex);
            }
        }
    }
    return true;
}

// the peer directories that are not this replica's own: a peer that names a directory this replica already reads -
// its own, or the same peer given twice - would be opened again as a second store, and every group in it read under
// two names. One list, for the scan at startup and for the store a restore reads through
std::vector<std::string> server_prompt_cache::peer_dirs() const {
    const auto own = own_dirs();

    std::vector<std::string> out;

    for (const auto & peer : disk_peers) {
        const auto clash = [&](const std::string & d) { return l2_same_directory(d, peer); };

        if (std::find_if(own.begin(), own.end(), clash) != own.end() ||
            std::find_if(out.begin(), out.end(), clash) != out.end()) {
            continue;
        }

        out.push_back(peer);
    }

    return out;
}

// where the next record goes: round-robin, since a record is small and its cost is the flush rather than the
// bytes, and spreading them leaves no device the only one a restore reads records from. A device that has
// refused the bytes is skipped: a record written to it would fail, and the conversation it describes would be
// lost for the sake of a directory that cannot take it
std::string server_prompt_cache::record_dir() {
    if (!dir_caps.empty() && dir_caps.size() == disk_dirs.size()) {
        // [dir-caps] the device with the most room under its cap; round-robin only among equals, from the cursor
        publish_dir_room();

        const size_t n    = disk_dirs.size();
        size_t       best = n;

        // [dir-caps] the record bytes each device holds, apart from what its pack stores hold: a record is small and
        // the packs are large, so balancing on the whole usage let a few hundred KiB of packs decide where every
        // record went - all of a run's records on one device, and a restart reading records from one device only
        // (test_cache_dir_caps). A device with no room under its cap, a read-only one and one that cannot take the
        // bytes are out of the pool whatever the balance says; the cursor breaks a tie
        std::vector<uint64_t> used(n, 0), pack_bytes(n, 0), ckpt_pack_bytes(n, 0);
        dir_usage(used);
        if (packs) {
            packs->add_bytes_by_dir(pack_bytes);
        }
        if (packs_ckpt) {
            packs_ckpt->add_bytes_by_dir(ckpt_pack_bytes);
        }

        const auto eligible = [&](size_t d) {
            return dir_room_[d] != cache_pack_store::ROOM_READ_ONLY && (packs == nullptr || packs->dir_takes_writes(d)) &&
                   dir_room_[d] > (int64_t) (dir_caps[d] / 16);
        };

        bool any_eligible = false;
        for (size_t d = 0; d < n; ++d) {
            any_eligible = any_eligible || eligible(d);
        }

        for (size_t k = 0; k < n; ++k) {
            const size_t d = (record_cursor_ + k) % n;

            if (any_eligible && !eligible(d)) {
                continue;
            }
            if (best == n || dir_room_[d] > dir_room_[best]) {
                best = d;
            }
        }

        if (any_eligible) {
            // the fewest record bytes, from the cursor: a conversation's chunk record and the record that supersedes
            // it land on different devices under a plan that turns over per write, so the balance counts what each
            // device still holds, not how many writes went there
            uint64_t least = UINT64_MAX;
            size_t   pick  = n;

            for (size_t k = 0; k < n; ++k) {
                const size_t d = (record_cursor_ + k) % n;
                if (!eligible(d)) {
                    continue;
                }
                const uint64_t sub = pack_bytes[d] + ckpt_pack_bytes[d] +
                                     (d < foreign_dir_.size() ? foreign_dir_[d] : 0);
                const uint64_t rec = used[d] > sub ? used[d] - sub : 0;
                if (pick == n || rec < least) {
                    least = rec;
                    pick  = d;
                }
            }

            if (pick < n) {
                best = pick;
            }
        }

        if (best == n) {
            // every writable device refused the bytes: the first writable one, and its write says so
            for (best = 0; best < n && dir_caps[best] == 0; ++best) {
            }
        }

        record_cursor_ = best + 1;

        return disk_dirs[best];
    }

    const auto dirs = own_dirs();

    for (size_t tries = 0; tries < dirs.size(); ++tries) {
        const size_t d = record_cursor_ % dirs.size();
        record_cursor_++;

        if (packs == nullptr || packs->dir_takes_writes(d)) {
            return dirs[d];
        }
    }

    // every device refused: the record goes to the one the rotation reached and its write says so
    return dirs[record_cursor_ % dirs.size()];
}

size_t server_prompt_cache::mapped() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.mapped();
    }

    return res;
}

size_t server_prompt_cache::bytes_to_restore(const server_prompt_cache_state & st) {
    if (!st.spilled()) {
        return st.size(); // the RAM tier: those buffers are what the restore reads
    }

    size_t bytes = st.spill_bytes;

    // a grouped record's rows live in the packs, not in its file; a store that cannot name them prices them
    // as nothing
    cache_pack_store * rows = st.from_peer ? peer_store(false) : packs.get();

    if (rows != nullptr) {
        for (const auto * list : { &st.groups, &st.draft_groups }) {
            std::vector<cache_pack_store::located_group> loc;
            std::string                                  err;
            if (rows->locate(*list, loc, err)) {
                for (const auto & g : loc) {
                    bytes += g.size;
                }
            }
        }
    }

    return bytes;
}

size_t server_prompt_cache::size_mapped() const {
    size_t res = 0;

    // the checkpoints of one conversation are shared by every entry that carries them: counted per entry they
    // would bill the tier for the same slab many times over
    std::unordered_set<const common_prompt_checkpoint *> seen;

    for (const auto & state : states) {
        res += state.data.main.capacity() + state.data.drft.capacity() + state.data.tail.capacity();

        for (const auto & c : state.prompt.checkpoints) {
            if (seen.insert(c.get()).second) {
                res += c->data_tgt.capacity() + c->data_dft.capacity() + c->data_spec.capacity();
            }
        }
    }

    return res;
}

void server_prompt_cache::mapped_breakdown(size_t & data, size_t & ckpt, size_t & n_entries, size_t & n_resident) const {
    data = 0;
    ckpt = 0;

    n_entries  = states.size();
    n_resident = 0;

    // same dedup as size_mapped(): a checkpoint shared by many entries is one slab
    std::unordered_set<const common_prompt_checkpoint *> seen;

    for (const auto & state : states) {
        const size_t own = state.data.main.capacity() + state.data.drft.capacity() + state.data.tail.capacity();
        data += own;

        if (own > 0) {
            n_resident++;
        }

        for (const auto & c : state.prompt.checkpoints) {
            if (seen.insert(c.get()).second) {
                ckpt += c->data_tgt.capacity() + c->data_dft.capacity() + c->data_spec.capacity();
            }
        }
    }
}

void server_prompt_cache::held_breakdown(size_t & bytes, size_t & n_held) const {
    bytes  = 0;
    n_held = 0;

    for (const auto & state : states) {
        // no file covers it and no write is carrying it: this state exists only in this process's RAM
        if (state.dropped || state.writing || state.spilled()) {
            continue;
        }

        const size_t own = state.data.main.capacity() + state.data.drft.capacity() + state.data.tail.capacity();

        if (own == 0) {
            continue;
        }

        bytes += own;
        n_held++;
    }
}

size_t server_prompt_cache::n_tokens_resident() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (state.resident && !state.writing) {
            res += state.n_tokens_indexed();
        }
    }

    return res;
}

size_t server_prompt_cache::n_tokens_largest_resident() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (state.resident && !state.writing && !state.broken) {
            res = std::max(res, (size_t) state.n_tokens_indexed());
        }
    }

    return res;
}

// enforce the disk cap by dropping the least-recently-used spilled entries, file and all.
// shared by update(), spill_all() and index_disk()
void server_prompt_cache::trim_disk() {
    // [dir-caps] whatever this pass removed, the stores place the next groups by the room that is left
    struct publish_at_exit {
        server_prompt_cache * c;
        ~publish_at_exit() { c->publish_dir_room(); }
    } publish_guard { this };

    if (!disk_dir.empty() && ggml_time_us() - t_foreign_scan > 60ll * 1000000) {
        scan_foreign(/*reap*/ true);
    }

    // first reap entries that have aged past reap_seconds: a spill nobody has touched for that long is dead,
    // whatever the size budget says
    if (reap_seconds > 0) {
        const int64_t now       = ggml_time_us();
        const int64_t threshold = reap_seconds * 1000000;
        for (auto it = states.begin(); it != states.end(); ) {
            if (it->spilled() && !it->resident && !it->from_peer && !it->preamble &&
                    !entry_held_by_sequence(it->uid) && now - it->t_last_used > threshold) {
                SRV_INF(" - L2: reaping spilled entry idle for %.0f s (%d tokens)\n",
                        (now - it->t_last_used) / 1e6, it->prompt.n_tokens());
                it = erase(it);
            } else {
                ++it;
            }
        }
    }

    // a group no record names is dead space, and a punch is the only way it comes back. Punch first, before any
    // entry is evicted: a punch costs a syscall per group and returns the bytes at once, while evicting a live
    // conversation costs its rows on the next request. The order used to be the other way round, so entries were
    // erased while megabytes of unreferenced groups sat on the same disk
    const size_t reclaimable = bytes_reclaimable();

    if (reclaimable > 0) {
        // under a budget, a punch is worth it once the dead part is a slice of it; without one, every death is
        // worth a punch, so the directory does not keep a conversation's windows for its whole life
        const size_t floor_bytes = limit_disk > 0 ? std::min<size_t>(limit_disk / 8, 128ull << 20) : 0;

        if (limit_disk == 0 || disk_size() > limit_disk || reclaimable >= floor_bytes) {
            reclaim_packs();
        }

        if (reclaim_deferred_) {
            // nothing to weigh without a budget: a punch it is waiting for cannot make the disk any room it needs,
            // and the trim has no figure to enforce
            if (limit_disk == 0) {
                return;
            }

            // the bytes are on their way back: a pass is being written and the punch runs when it is done. Waiting
            // for it is right only while those bytes cover the overshoot - a deferral under a budget that is
            // already over it, by more than the dead rows it holds, is the budget not being enforced at all, which
            // under a steady run of passes is every time. What the pending punch will not give back is evicted now
            const size_t dead = bytes_reclaimable();

            if (disk_size() <= limit_disk + dead) {
                SRV_INF(" - L2: a punch is pending with %.3f MiB of dead rows, which covers the overshoot "
                        "(%.3f / %.3f MiB); waiting for it\n",
                        dead / (1024.0 * 1024.0), disk_size() / (1024.0 * 1024.0), limit_disk / (1024.0 * 1024.0));
                return;
            }

            SRV_INF(" - L2: a punch is pending with %.3f MiB of dead rows, which does not cover the overshoot "
                    "(%.3f / %.3f MiB); evicting what it will not give back\n",
                    dead / (1024.0 * 1024.0), disk_size() / (1024.0 * 1024.0), limit_disk / (1024.0 * 1024.0));
        }
    }

    if (limit_disk == 0) {
        return;
    }

    // [trim] the exit flush and destroy() after it only write: what they put over the budget is the next start's
    if (shutdown_flush || shutdown_keep) {
        return;
    }

    const bool hard = trim_accrue();

    // still over the budget: now a conversation goes, least recently used first. Its groups become reclaimable only
    // when its entry is gone, so the punch after each eviction is what the budget actually gets back
    while (disk_size() > limit_disk) {
        if (!hard && trim_bytes_per_min > 0 && trim_allow <= 0.0) {
            break;
        }

        auto it = lru_find(states, [this, hard](const server_prompt_cache_state & st) {
            return trim_candidate(st, hard);
        });

        if (it == states.end()) {
            // dropping entries only frees their groups once those are punched, which the loop below would then
            // have to do; a store that cannot punch returns 0 and the loop ends, so no spin
            if (reclaim_packs() > 0) {
                continue;
            }
            // [index-view] a record whose view left the index is still on disk and still charged to the budget:
            // the oldest goes, its group references given back from the header the record kept
            {
                const auto un = l2_unindexed_records();
                bool removed = false;
                for (const auto & [mtime, path] : un) {
                    if (disk_size() <= limit_disk) {
                        break;
                    }
                    struct stat sb;
                    const size_t bytes = ::stat(path.c_str(), &sb) == 0 ? (size_t) sb.st_blocks * 512 : 0;
                    SRV_INF(" - L2: evicting the unindexed record %s (%.3f MiB) for the disk budget\n",
                            path.c_str(), bytes / (1024.0 * 1024.0));
                    l2_unref_record(path);
                    if (unlink_own(path, "disk budget eviction of an unindexed record")) {
                        foreign_bytes = foreign_bytes > bytes ? foreign_bytes - bytes : 0;
                        removed = true;
                    }
                }
                if (removed) {
                    continue;
                }
            }
            const int64_t now = ggml_time_us();
            if (now - t_trim_stuck_log > 60ll * 1000000) {
                t_trim_stuck_log = now;
                SRV_WRN(" - L2: over the disk budget (%.3f / %.3f GiB) and every record is in use or used in the last "
                        "%lld s; trimming waits\n", disk_size() / (1024.0*1024.0*1024.0),
                        limit_disk / (1024.0*1024.0*1024.0), (long long) trim_recent_s);
            }
            break;
        }

        // a peer's read through the serve marks the file, not the entry: a newer mark puts it back in line
        if (refresh_use(*it)) {
            continue;
        }

        const size_t before = disk_size();
        const size_t bytes  = it->spill_bytes;

        SRV_WRN(" - L2: disk limit reached (%.3f / %.3f GiB), removing oldest spilled entry (idle %.0f s)\n",
                before / (1024.0*1024.0*1024.0), limit_disk / (1024.0*1024.0*1024.0),
                (ggml_time_us() - it->t_last_used) / 1e6);

        erase(it);

        // the entry's groups are free now: giving them back is what the budget asked for, and the record that
        // named them may be the only thing that was holding the disk over the limit
        reclaim_packs();

        const size_t after = disk_size();
        trim_allow -= (double) std::max(bytes, before > after ? before - after : 0);

        if (reclaim_deferred_) {
            // a pass is being written, so the punch of those groups is the next pass's. Evicting another entry
            // now would drop a conversation whose neighbour's bytes have not even been asked for yet
            break;
        }
    }

    if (!dir_caps.empty() && !reclaim_deferred_) {
        trim_dirs();
    }
}

// [trim] a record the budget may take: our own file, at rest, held by nothing, and not used recently. A use in the
// last two minutes holds it even under the disk-full guard: that is a read in flight
bool server_prompt_cache::trim_candidate(const server_prompt_cache_state & st, bool hard) const {
    if (!st.spilled() || st.resident || st.from_peer || st.preamble || st.writing || st.loading > 0 || st.dropped ||
            entry_held_by_sequence(st.uid) || !st.prompt.delta_pins.empty()) {
        return false;
    }
    const int64_t idle_s = (ggml_time_us() - st.t_last_used) / 1000000;
    return idle_s >= (hard ? std::min<int64_t>(trim_recent_s, 120) : trim_recent_s);
}

// [trim] fold the record's last-use mark into the entry; true when it moved the entry's last use
bool server_prompt_cache::refresh_use(server_prompt_cache_state & st) {
    const int64_t mark = cache_vfs_last_use(st.spill_path);
    if (mark <= st.t_use_mark) {
        return false;
    }
    st.t_use_mark = mark;
    const int64_t t = ggml_time_us() - std::max<int64_t>(0, (int64_t) time(nullptr) - mark) * 1000000;
    if (t <= st.t_last_used) {
        return false;
    }
    st.t_last_used = t;
    return true;
}

// [trim] the rate bound: bytes accrue at trim_bytes_per_min, at most a minute's worth, and each eviction spends what
// it gave back. Returns true under the disk-full guard, where the bound is off
bool server_prompt_cache::trim_accrue() {
    const int64_t now = ggml_time_us();
    if (t_trim_tick_us == 0) {
        t_trim_tick_us = now;
    }
    const double per_min = (double) trim_bytes_per_min;
    trim_allow     = std::min(per_min, trim_allow + per_min * (double) (now - t_trim_tick_us) / 60e6);
    t_trim_tick_us = now;

#if !defined(_WIN32)
    if (trim_free_floor > 0) {
        for (const auto & d : own_dirs()) {
            struct statvfs vs {};
            if (::statvfs(d.c_str(), &vs) == 0 && (uint64_t) vs.f_bavail * vs.f_frsize < trim_free_floor) {
                return true;
            }
        }
    }
#endif
    return false;
}

bool server_prompt_cache::trim_due() {
    if (limit_disk == 0 || disk_dir.empty() || shutdown_flush || shutdown_keep) {
        return false;
    }
    if (ggml_time_us() - t_trim_tick_us < 1000000) {
        return false;
    }
    return disk_size() > limit_disk;
}

void server_prompt_cache::spill_all() {
    if (disk_dir.empty()) {
        return;
    }

    std::vector<uint64_t> uids;
    size_t n_over_time = 0;
    for (auto & state : states) {
        // [l2-wear] the flush a shutdown pays for, apart from an eviction's: it is the write that keeps a
        // conversation across a restart, and the one an operator should be able to see the price of
        if (ram_first && state.prompt.batch && !batch_shutdown_write) {
            continue; // [ram-first] a batch conversation is not worth the shutdown's write time
        }
        if (shutdown_flush && state.resident && !state.writing && shutdown_out_of_time()) {
            n_over_time++;
            continue;
        }
        if (state.resident && !state.writing && spill(state, /*release_ram*/ true, L2_WEAR_SHUTDOWN)) {
            uids.push_back(state.uid);
        }
    }

    if (n_over_time > 0) {
        SRV_WRN(" - L2: [shutdown] time budget reached: %zu resident entr%s not spilled\n",
                n_over_time, n_over_time == 1 ? "y" : "ies");
    }

    // shutdown and idle sleep: the files must be on disk before the process or the model goes
    wait_writes();

    size_t n_bytes = 0;
    for (const auto & state : states) {
        if (state.spilled() && std::find(uids.begin(), uids.end(), state.uid) != uids.end()) {
            n_bytes += state.spill_bytes;
        }
    }

    trim_disk();

    if (!uids.empty()) {
        SRV_INF(" - L2: spilled %zu remaining cache entries (%.3f MiB) to %s\n",
                uids.size(), n_bytes / (1024.0 * 1024.0), disk_dir.c_str());
    }
}

void server_prompt_cache::mirror_resident() {
    if (disk_dir.empty()) {
        return;
    }

    // staged, not waited for: the pass hands the writer what it has and returns. Waiting here put every mirror's
    // whole write on the server thread, the stall the spill path was made asynchronous to avoid; the next pass
    // skips an entry still on its way, so passes never overlap on one entry
    size_t n_entries = 0;
    size_t n_bytes   = 0;

    for (auto & state : states) {
        if (!state.resident || state.spilled() || state.writing) {
            continue; // not in RAM, already on disk, or on its way
        }
        const size_t staged = mirror(state);
        if (staged > 0) {
            n_entries++;
            n_bytes += staged;
        }
    }

    if (n_entries > 0) {
        SRV_INF(" - L2: mirroring %zu resident cache entries (%.3f MiB) through the writer to %s\n",
                n_entries, n_bytes / (1024.0 * 1024.0), disk_dir.c_str());
    }
}

// [near-superseded] one record the scan keeps as a candidate superseder: the tokens it names, with their images,
// whether it came from a peer's directory (never ours to remove, and not a copy to lean on) and the file it is in
struct l2_prefix_root {
    std::shared_ptr<l2_spill_index_entry> idx;
    bool                                  from_peer = false;
    std::string                           path;
};

// [near-superseded] how a record stands against the longer ones a scan has already accepted
struct l2_prefix_scan {
    int    kind  = 0;     // 0 no longer record covers it, 1 its tokens are a prefix of one, 2 near-prefixed enough
    size_t lcp   = 0;     // what the record it loses to covers of it
    size_t by    = 0;     // that record's index in the scan's list
    bool   media = false; // the text alone agreed with a longer record and an image inside the span did not
};

// [near-superseded] the comparison on text tokens, images stripped: the old test, and what a near verdict would be
// without the images. Kept only to count how often the whole prompt disagrees with it, which is what a dry run
// reports and why the scan is not on text tokens
static bool l2_text_prefix_agrees(const server_tokens & a, const server_tokens & b, int pct, int min_tokens) {
    const auto ta = a.get_text_tokens();
    const auto tb = b.get_text_tokens();

    if (tb.size() <= ta.size()) {
        return false;
    }

    size_t n = 0;
    while (n < ta.size() && ta[n] == tb[n]) {
        n++;
    }

    return n == ta.size() || l2_near_superseded(n, ta.size(), pct, min_tokens);
}

static l2_prefix_scan l2_scan_prefix(const server_tokens & toks, const std::vector<l2_prefix_root> & roots,
        int pct, int min_tokens) {
    l2_prefix_scan res;

    for (size_t i = 0; i < roots.size(); i++) {
        const auto & rt = roots[i].idx->tokens;

        if (rt.size() <= toks.size()) {
            continue; // only a longer record leaves an older one with nothing but its tail to prefill
        }

        // the whole prompt, images included: get_common_prefix compares a media chunk by its id, so two records
        // whose screenshots differ stop at the image rather than at whatever their text does
        const size_t lcp = toks.get_common_prefix(rt);

        if (lcp == toks.size()) {
            res.kind = 1;
            res.lcp  = lcp;
            res.by   = i;
            return res;
        }

        if (l2_near_superseded(lcp, toks.size(), pct, min_tokens)) {
            res.kind = 2;
            res.lcp  = lcp;
            res.by   = i;
            return res;
        }

        // the divergence is an image: the text alone would have called this a superseded depth of that record, and
        // the whole prompt does not. Counted, because it is the count a dry run reports and the reason the scan is
        // not on text tokens
        if (!res.media && (toks.has_media() || rt.has_media()) && l2_text_prefix_agrees(toks, rt, pct, min_tokens)) {
            res.media = true;
        }
    }

    return res;
}

// [near-superseded] the token count a record's name carries: l2p-<model key>-<n_tokens>-<hash>.spill, and the key
// itself holds a dash, so the count is the field between the last two separators
static int l2_tokens_from_name(const std::string & name) {
    std::string stem = name;
    const std::string ext = ".spill";

    if (stem.size() > ext.size() && stem.compare(stem.size() - ext.size(), ext.size(), ext) == 0) {
        stem.resize(stem.size() - ext.size());
    }

    const size_t last = stem.rfind('-');
    const size_t prev = last == std::string::npos || last == 0 ? std::string::npos : stem.rfind('-', last - 1);

    if (prev == std::string::npos) {
        return -1;
    }

    return std::atoi(stem.substr(prev + 1, last - prev - 1).c_str());
}

std::vector<l2_near_superseded_dir> l2_report_near_superseded(const std::vector<std::string> & dirs, int pct, int min_tokens) {
    std::vector<l2_near_superseded_dir> out(dirs.size());

    for (size_t i = 0; i < dirs.size(); i++) {
        out[i].dir = dirs[i];
    }

    struct candidate {
        size_t   dir      = 0;
        std::string path;
        size_t   bytes    = 0;
        int      n_tokens = 0;
        std::shared_ptr<l2_spill_index_entry> idx = std::make_shared<l2_spill_index_entry>();
    };

    std::vector<candidate> found;

    for (size_t d = 0; d < dirs.size(); d++) {
        std::error_code ec;

        // read-only: a directory that is not there, or not readable, is a line and not a failure
        if (!std::filesystem::is_directory(dirs[d], ec)) {
            continue;
        }

        for (const auto & entry : std::filesystem::directory_iterator(dirs[d], ec)) {
            if (ec) {
                break;
            }

            const std::string name = entry.path().filename().string();

            // every record in the directory, whatever its key: the point is to measure a box whose model this is
            // not, and a header alone says what the record holds
            if (name.rfind(L2_SPILL_PREFIX, 0) != 0 || entry.path().extension() != ".spill") {
                continue;
            }

            std::error_code es;
            const auto bytes = std::filesystem::file_size(entry.path(), es);
            if (es) {
                continue;
            }

            candidate c;
            c.dir      = d;
            c.path     = entry.path().string();
            c.bytes    = (size_t) bytes;
            c.n_tokens = l2_tokens_from_name(name);

            found.push_back(std::move(c));
        }
    }

    // longest first, as the scan does: a longer record can only be covered by a record longer than it
    std::sort(found.begin(), found.end(),
              [](const candidate & a, const candidate & b) { return a.n_tokens > b.n_tokens; });

    std::vector<l2_prefix_root> roots;

    for (auto & c : found) {
        auto & r = out[c.dir];

        r.files++;
        r.bytes += c.bytes;

        // has_mtmd is true whatever this box runs: the record says whether it carries a chunk, and a reader that
        // passed false would refuse the record rather than measure it
        std::ifstream f(c.path, std::ios::binary);
        uint32_t      version = 0;

        if (!f || !l2_read_header(f, c.path, /*has_mtmd*/ true, c.idx.get(), &version, nullptr) || c.idx->tokens.size() == 0) {
            r.unreadable++;
            continue;
        }

        const auto scan = l2_scan_prefix(c.idx->tokens, roots, pct, min_tokens);

        if (scan.kind == 1) {
            r.exact_files++;
            r.exact_bytes += c.bytes;
        } else if (scan.kind == 2) {
            r.near_files++;
            r.near_bytes += c.bytes;
            // every directory given is one of ours, so a near-superseded record here is what the reap would take
            r.reap_files++;
            r.reap_bytes += c.bytes;
        } else {
            roots.push_back(l2_prefix_root{ c.idx, false, c.path });
        }

        if (scan.media) {
            r.media_files++;
        }
    }

    return out;
}

void server_prompt_cache::index_disk() {
    if (disk_dir.empty()) {
        return;
    }

#if !defined(_WIN32)
    // a shared lock per key for the life of the process: scan_foreign() reaps another key only when it can take
    // this lock exclusively, so a live server's files are never removed under it
    if (key_lock_fd < 0) {
        key_lock_fd = ::open(l2_join(disk_dir, "lock-" + model_key).c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (key_lock_fd >= 0 && ::flock(key_lock_fd, LOCK_SH | LOCK_NB) != 0) {
            SRV_WRN(" - L2: cannot share the key lock of %s: %s\n", model_key.c_str(), strerror(errno));
        }
    }
    // [dir-caps] a server that still keeps its lock in the read-only directory looks for ours there: held, never
    // created, since nothing new is written into that directory
    if (key_lock_fd_legacy < 0 && !meta_legacy_dir.empty()) {
        key_lock_fd_legacy = ::open(l2_join(meta_legacy_dir, "lock-" + model_key).c_str(), O_RDWR | O_CLOEXEC);
        if (key_lock_fd_legacy >= 0 && ::flock(key_lock_fd_legacy, LOCK_SH | LOCK_NB) != 0) {
            SRV_WRN(" - L2: cannot share the key lock of %s in %s: %s\n", model_key.c_str(), meta_legacy_dir.c_str(),
                    strerror(errno));
        }
    }
#endif

    struct scan_at_exit {
        server_prompt_cache * c;
        ~scan_at_exit() { c->scan_foreign(/*reap*/ true); }
    } scan_guard { this };

    const std::string prefix = std::string(L2_SPILL_PREFIX) + model_key + "-";

    // records of another model or another geometry, by the key in their name: not read, not indexed and not
    // unlinked. A record is keyed by every input that lays out the state - the model and its file, the context per
    // slot, how many sequences share it, the speculative draft's window and its model - so a run under a different
    // geometry finds its own key empty and leaves the other's files where they are
    std::map<std::string, size_t> strangers;

    struct candidate {
        std::string          path;
        size_t               bytes;
        int64_t              mtime;
        int64_t              use        = 0; // [trim] last use, unix seconds: the mark, else the write
        int                  n_tokens   = 0; // parsed from the filename
        bool                 superseded = false;
        bool                 salvaged   = false; // no manifest: the entry is the whole windows, not the record
        bool                 from_peer  = false; // indexed from a peer's directory: not ours to remove
        // shared: server_tokens is move-only, and the sort below wants the candidate copy-assignable
        std::shared_ptr<l2_spill_index_entry> idx = std::make_shared<l2_spill_index_entry>();
    };

    std::vector<candidate> found;

    size_t n_indexed        = 0;
    size_t n_bytes          = 0;
    size_t n_tokens_indexed = 0;

    const auto own = own_dirs();
    std::vector<std::string> scan_dirs = own;

    // a peer that names a directory this replica already scans - its own, or the same peer given twice - would be
    // read a second time, and every record in it indexed twice: once per name. Read once, and said. The list itself
    // is peer_dirs(), which the store a restore reads through is built from as well: the two must agree, or a record
    // is indexed once and its rows are read from two stores
    for (const auto & peer : disk_peers) {
        const auto same = std::find_if(scan_dirs.begin(), scan_dirs.end(),
                [&](const std::string & d) { return l2_same_directory(d, peer); });

        if (same != scan_dirs.end()) {
            SRV_WRN(" - L2: peer %s is the directory already scanned as %s - read once\n", peer.c_str(), same->c_str());
        }
    }

    for (const auto & peer : peer_dirs()) {
        scan_dirs.push_back(peer);
    }

    for (const auto & scan_dir : scan_dirs) {
    const bool scan_peer = std::find(own.begin(), own.end(), scan_dir) == own.end();
    const int64_t L2_TMP_SALVAGE_AGE_S = 10;

    std::vector<cache_vfs_entry> listed;
    {
        std::string lerr;
        cache_vfs_list(scan_dir, listed, lerr);
    }
    // a salvaged record joins the listing, so a pass that used one is run again over the fresh directory
    const size_t found0 = found.size();
    for (int pass = 0; pass < 2; ++pass) {
    bool relist = false;
    for (const auto & entry : listed) {
        const std::string name = entry.name;

        // [salvage] the .tmp of a record whose writer was killed: it holds the header of a record that never got its
        // name, and the row groups it names are in the packs. A .tmp with no writer behind it is one nobody has
        // touched for a while - a live write updates its mtime in every block it puts down
        if (!scan_peer && name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) {
            const std::string record = name.substr(0, name.size() - 4);
            const std::string tmp_path = l2_join(scan_dir, name);

            // the listing's mtime is a filesystem clock, not a unix one: the age this rule is about is asked here
            struct stat ts {};
            const int64_t age = ::stat(tmp_path.c_str(), &ts) == 0 ? (int64_t) time(nullptr) - (int64_t) ts.st_mtime : -1;

            if (age >= L2_TMP_SALVAGE_AGE_S && !l2_record_prefix(record, prefix).empty() &&
                    l2_salvage_tmp(tmp_path, scan_dir, model_key, has_mtmd, state_recurrent,
                                   packs.get(), packs_ckpt.get())) {
                relist = true;
                break;
            }
            continue;
        }

        // the model key is part of the name, so entries of another key are never opened - and never removed: a
        // key of another model or of another geometry is somebody else's cache, and it is said out loud instead,
        // because a silent skip reads exactly like a cache that was lost
        const bool is_spill = name.size() > 6 && name.compare(name.size() - 6, 6, ".spill") == 0;
        // [shard] a record under an alias key (the path key a content key replaced) is this model's too
        const std::string & key_prefix = l2_record_prefix(name, prefix);
        if (key_prefix.empty() || !is_spill) {
            if (name.rfind(L2_SPILL_PREFIX, 0) == 0 && is_spill) {
                const size_t key_at  = std::string(L2_SPILL_PREFIX).size();
                const size_t key_end = name.find('-', name.find('-', key_at) + 1);
                const std::string other = key_end == std::string::npos ? std::string("?")
                        : name.substr(key_at, key_end - key_at);
                strangers[other]++;
            }
            continue;
        }

        candidate c;
        c.path   = l2_join(scan_dir, name);
        c.bytes  = (size_t) entry.size;
        c.mtime  = entry.mtime;
        {
            const size_t p = key_prefix.size();
            const size_t q = name.find('-', p);
            if (q != std::string::npos) {
                c.n_tokens = std::atoi(name.substr(p, q - p).c_str());
            }
        }
        c.from_peer = scan_peer;
        if (!scan_peer) {
            struct stat us {};
            c.use = std::max<int64_t>(cache_vfs_last_use(c.path), ::stat(c.path.c_str(), &us) == 0 ? (int64_t) us.st_mtime : 0);
        }
        found.push_back(std::move(c));
    }
    if (!relist) {
        break;
    }
    found.resize(found0);
    std::string lerr;
    cache_vfs_list(scan_dir, listed, lerr);
    }
    }

    // every directory has been read once and every record is processed once below. The processing used to sit
    // inside the per-directory loop with `found` living outside it, so with a pool of two directories the first
    // directory's records were indexed a second time - twice in the index, twice in the refcounts, twice against
    // the budget - and the header reader appended their checkpoint and group lists to the same entry again

    // longest first, so the longest snapshot of a token prefix is a root and every strictly shorter one
    // with that prefix is a superseded intermediate depth of the same conversation. a mirror writes a
    // fresh full snapshot each time a conversation grows, so without this the disk keeps every depth it
    // ever had (300+ files, ~1 TiB, mostly superseded) while age-based eviction dropped the newest
    // snapshot of an old conversation in favour of stale ones
    std::sort(found.begin(), found.end(),
              [](const candidate & a, const candidate & b) { return a.n_tokens > b.n_tokens; });

    std::vector<l2_prefix_root> roots;
    size_t n_superseded   = 0;
    size_t n_near         = 0;
    size_t n_media_kept   = 0;
    size_t n_reaped       = 0;
    size_t n_reaped_bytes = 0;
    size_t n_grouped      = 0;
    size_t n_torn         = 0;

    // a record whose header cannot be read is put aside under a name nothing matches: it stays for whoever wants
    // to look at it, and no later start pays for it again. A peer's file is not ours to rename
    const auto quarantine = [&](const std::string & path) {
        const auto parent = std::filesystem::path(path).parent_path();

        for (const auto & dir : own) {
            std::error_code eq;
            if (parent.empty() || !std::filesystem::equivalent(parent, dir, eq)) {
                continue;
            }

            std::error_code rn;
            std::filesystem::rename(path, path + ".corrupt", rn);

            if (rn) {
                SRV_WRN(" - L2: %s is corrupt and could not be put aside (%s)\n", path.c_str(), rn.message().c_str());
            } else {
                SRV_WRN(" - L2: %s is corrupt - put aside as %s.corrupt\n", path.c_str(), path.c_str());
            }
            return;
        }

        SRV_WRN(" - L2: %s is corrupt (a peer's file, left where it is)\n", path.c_str());
    };

    for (auto & c : found) {
        try {
        const auto     fp         = cache_vfs_istream(c.path);
        std::istream & f          = *fp;
        uint32_t      version    = 0;
        bool          bad_header = false;

        if (!f || !l2_read_header(f, c.path, has_mtmd, c.idx.get(), &version, &bad_header)) {
            if (bad_header) {
                quarantine(c.path);
            }
            c.n_tokens = -1; // unreadable or empty: left where it is, not judged, not indexed
            continue;
        }

        if (c.idx->tokens.size() == 0) {
            c.n_tokens = -1;
            continue;
        }

        // a v7 record is only a finished record when its manifest is there. Behind a missing one are the bytes
        // a write managed to land, whose whole windows may still be in the pack store - a shorter conversation,
        // not a lost one. What cannot be salvaged stays on disk: a later write to the same path replaces it
        if (version >= L2_SPILL_VERSION_SECTIONS) {
            uint64_t record_bytes = 0;

            if (l2_read_manifest(f, c.path, version, c.idx->sections, record_bytes)) {
                c.idx->has_tail = l2_find_section(c.idx->sections, L2_SECTION_TAIL) != nullptr;
                c.idx->draft_tail = l2_find_section(c.idx->sections, L2_SECTION_DRFT_TAIL) != nullptr;
            } else {
                // the rows a torn record names are in the store of whoever wrote it: a peer's in the peer's packs,
                // which ours never held. Checked against ours, every peer's torn record was unsalvageable
                const cache_pack_store * salvage_in = c.from_peer ? peer_store(false) : packs.get();

                if (salvage_in != nullptr && l2_salvage_grouped(c.path, *c.idx, *salvage_in, state_recurrent)) {
                    c.salvaged = true;
                } else {
                    c.n_tokens = -1;
                    n_torn++;
                    continue;
                }
            }
        }

        if (grouped_record(*c.idx) && !packs) {
            // the rows this record names live in a pack store this server did not open: the flag is off, the
            // directory would not open, or these are another model's files. The conversation is a miss and the
            // file is not indexed - nor is it this build's to delete, since its rows are in the packs beside it
            c.n_tokens = -1;
            n_grouped++;
            continue;
        }

        // [near-superseded] the whole prompt is compared, images included: a longer record that covers almost all of
        // this one makes it a stale depth, since its tail past the shared prefix is all a restore would prefill. On
        // text alone two records whose screenshots differ would be one conversation
        const auto scan = l2_scan_prefix(c.idx->tokens, roots, near_superseded_pct, near_superseded_min_tokens);

        c.superseded = scan.kind != 0;
        if (scan.media) {
            n_media_kept++;
        }

        if (c.superseded) {
            n_superseded++;

            if (scan.kind == 2) {
                n_near++;

                // and the file goes now, not when the budget next runs out: the bytes it holds are another
                // conversation's room. Only ours, and only when the record that outranks it is ours too - a peer's
                // file is not ours to remove, and a record on another disk is not a copy to lean on
                const bool ours = !c.from_peer && !roots[scan.by].from_peer;

                if (ours && unlink_own(c.path, "near-superseded at startup")) {
                    n_reaped++;
                    n_reaped_bytes += c.bytes;
                    c.n_tokens = -1; // the file is gone: nothing to index, and no budget to charge
                }
            }
        } else {
            roots.push_back(l2_prefix_root{ c.idx, c.from_peer, c.path });
        }
        } catch (const std::exception & err) {
            // every field the readers size a buffer from is bounded; this keeps a shape nobody thought of from
            // turning one bad file into a server that cannot start
            SRV_WRN(" - L2: %s: %s\n", c.path.c_str(), err.what());
            quarantine(c.path);
            c.n_tokens = -1;
        }
    }

    if (!strangers.empty()) {
        std::string which;
        size_t      n = 0;

        for (const auto & [key, count] : strangers) {
            n += count;
            which += (which.empty() ? "" : ", ") + key + " (" + std::to_string(count) + ")";
        }

        SRV_INF(" - L2: %zu record(s) belong to another model or geometry: not read, not indexed, not removed (%s)\n",
                n, which.c_str());
    }

    if (n_superseded > 0) {
        SRV_INF(" - L2: %zu superseded intermediate snapshot(s) found on disk (%zu of them near-prefixed: a longer "
                "record covers %d%% of their tokens); they are dropped first under the budget\n",
                n_superseded, n_near, near_superseded_pct);
    }

    if (n_near > 0) {
        // the bytes are worth nothing once a longer record serves the prefix: its own tail is all a restore of it
        // would prefill. Said at startup because a reap that took nothing is otherwise indistinguishable from a
        // scan that found nothing
        SRV_INF(" - L2: reaped %zu near-superseded snapshot(s), %.3f MiB: a longer record of the same conversation "
                "covers at least %d%% of their tokens, so a restore of that prefix re-prefills only its tail\n",
                n_reaped, n_reaped_bytes / (1024.0 * 1024.0), near_superseded_pct);
    }

    if (n_media_kept > 0) {
        SRV_INF(" - L2: %zu record(s) whose text alone looked superseded were kept: an image inside the shared span "
                "differs, so they are not the same conversation\n", n_media_kept);
    }

    if (n_grouped > 0) {
        SRV_INF(" - L2: %zu record(s) on disk name row groups and the pack store is not open; those conversations "
                "prefill and their files are left alone\n", n_grouped);
    }

    if (n_torn > 0) {
        SRV_INF(" - L2: %zu record(s) on disk have no usable manifest - their write did not finish; those "
                "conversations prefill and their files are left alone\n", n_torn);
    }

    // live snapshots newest first, so a budget smaller than what is on disk keeps the most recently used
    std::sort(found.begin(), found.end(), [](const candidate & a, const candidate & b) {
        if (a.superseded != b.superseded) {
            return !a.superseded;
        }
        return a.mtime > b.mtime;
    });

    // [trim] every record is indexed: a directory over its budget is trimmed by trim_disk(), by last use and at
    // its rate, not here in one sweep by write time
    size_t n_kept = 0;
    for (const auto & c : found) {
        if (c.n_tokens < 0) {
            continue;
        }
        if (n_kept != (size_t) (&c - found.data())) {
            found[n_kept] = std::move(c);
        }
        n_kept++;
    }
    found.resize(n_kept);

    // back to oldest first, so insertion order and t_last_used agree with the LRU
    std::reverse(found.begin(), found.end());

    const int64_t t_now    = ggml_time_us();
    const int64_t wall_now = (int64_t) time(nullptr);


    for (size_t i = 0; i < found.size(); ++i) {
        const candidate & c = found[i];

        // checkpoints are not spilled (they are shared with the slot and immutable), so the entry
        // comes back with its final state only; the header keeps their metadata for a reader, and a v4 file
        // carries the state of the newest ones - kept below
        server_prompt_cache_state state;

        // [index-view] a record on disk is a view, ours as well as a peer's: a hash per block of its tokens and their
        // number, not the token list - 0.49 GiB for the 4,876 records of a halo, charged to no budget.
        // materialize_view() reads the tokens back out of the header when the entry is picked for a restore
        state.view_tokens   = (int) c.idx->tokens.size();
        state.view_media    = c.idx->tokens.has_media();
        state.view_has_mtmd = c.idx->tokens.has_mtmd;
        state.view_blocks   = std::make_shared<std::array<uint64_t, 512>>();
        state.view_n_blocks = l2_view_hash(c.idx->tokens, *state.view_blocks, state.view_tail, state.view_block);

        state.prompt.deep_reuse = c.idx->deep_reuse;
        state.prompt.delta      = c.idx->delta;
        state.prompt.lora       = c.idx->lora;

        // keep the metadata of the checkpoints this file can restore from, in header order with the byte counts
        // unspill() slices by, in the one shape a live write and a scan both describe
        l2_set_spilled_ckpts(state, c.idx->checkpoints, c.idx->ckpt_state_bytes, c.idx->ckpt_named);

        // a v8 record holds its named checkpoint states the same way it holds its rows. A peer's states live in
        // the peer's own store, so they are named for the read and never counted as held here
        if (packs_ckpt && !c.from_peer) {
            std::vector<cache_group_id> named;
            for (const auto & id : state.spilled_ckpt_named) {
                if (id.hash_hi != 0 || id.hash_lo != 0) {
                    named.push_back(id);
                }
            }
            if (!named.empty()) {
                set_entry_ckpt_groups(state, std::move(named));
            }
        }
        state.spill_path        = c.path;
        state.spill_bytes       = c.bytes;
        state.from_peer         = c.from_peer;
        state.prompt.owner      = c.from_peer ? l2_owner_of(c.path) : std::string();
        state.spilled_tail      = c.idx->has_tail;
        state.spilled_drft_tail = c.idx->draft_tail;
        state.salvaged          = c.salvaged;
        state.resident          = false; // on disk, not in RAM

        // keep the relative order of the files, and every restored entry older than this run's
        state.t_last_used = t_now - (int64_t) (found.size() - i);
        // [trim] an own record's last use survives the restart: the trim's order and its recent window read it
        if (!c.from_peer && c.use > 0) {
            state.t_last_used = t_now - std::max<int64_t>(0, wall_now - c.use) * 1000000 - (int64_t) (found.size() - i);
            state.t_use_mark  = c.use;
        }

        // a record holds its groups: while this entry is indexed, the rows it names are not free to punch.
        // index_disk() runs once, before anything can drop an entry, and mark_seeded() is what tells the store
        // that every record has now said which groups it names
        if (!c.idx->groups.empty() || !c.idx->draft_groups.empty()) {
            if (c.from_peer) {
                // a peer's groups are not in our stores: the list is kept so the entry can be restored from, but
                // taking references on ids our packs never held would invent them - and a punch would then find
                // them "unreferenced" in a store that does not contain them
                state.groups       = c.idx->groups;
                state.draft_groups = c.idx->draft_groups;
            } else {
                // a record whose groups the store does not hold cannot install: it is indexed so a budget or a
                // punch can still reason about it, and marked so no request takes it as a match
                state.broken = set_entry_groups(state, c.idx->groups, c.idx->draft_groups) > 0;
            }
        }

        n_bytes          += c.bytes;
        n_tokens_indexed += state.n_tokens_indexed();
        n_indexed++;

        states.push_back(std::move(state));
    }

    // [index-view] the views the caps allow: the directories are listed here in full, and only the caps decide how
    // many of those records this replica keeps in RAM
    trim_own_index();
    trim_peer_index();
    trim_index_entries();

    if (found.empty()) {
        return;
    }

    if (n_indexed > 0) {
        SRV_INF(" - L2: indexed %zu cache entries from disk (%zu tokens, %.3f MiB) in %s\n",
                n_indexed, n_tokens_indexed, n_bytes / (1024.0 * 1024.0), disk_dir.c_str());
    }

    load_preamble_list();
    load_sessions_log();
}

// [peer-index] the request's own blocks, built once per lookup and only if a peer view is compared: a lookup over
// our own entries reads no hashes at all. One vector per block size, since a view's block is its record's
struct l2_peer_probe {
    const server_tokens *                    t        = nullptr;
    size_t                                   n_tokens = 0;
    std::map<size_t, std::vector<uint64_t>>  cache;

    void build(const server_tokens & toks) {
        t        = &toks;
        n_tokens = toks.size();
    }

    const std::vector<uint64_t> & blocks(size_t block) {
        const auto it = cache.find(block);

        if (it != cache.end()) {
            return it->second;
        }

        const size_t          nb = n_tokens / block;
        std::vector<uint64_t> out(nb);

        for (size_t b = 0; b < nb; ++b) {
            out[b] = l2_view_block_hash(*t, b * block, block);
        }

        return cache.emplace(block, std::move(out)).first->second;
    }
};

// [peer-index] the prefix an entry shares with a request. A view is compared on its blocks: the answer is exact for
// a record the request covers whole - the case a restore is made of - and rounded down to a block otherwise, which
// is a lower bound. The entry is materialized before anything is installed, and its lcp is recomputed from the
// tokens then, so a restore never takes rows for tokens the request does not have
static int l2_entry_lcp(const server_prompt_cache_state & st, const server_tokens & tokens, l2_peer_probe & probe) {
    if (!st.view_indexed()) {
        return (int) st.prompt.tokens.get_common_prefix(tokens);
    }

    if (probe.t == nullptr) {
        probe.build(tokens);
    }

    const size_t        block = st.view_block != 0 ? st.view_block : l2_view_block_for(st.view_tokens);
    const auto &        pb    = probe.blocks(block);
    const size_t        nb    = st.view_n_blocks;
    const auto &        vb    = *st.view_blocks;
    size_t              k     = 0;

    while (k < nb && k < pb.size() && vb[k] == pb[k]) {
        k++;
    }

    if (k == nb) {
        const size_t r = (size_t) st.view_tokens % block;

        if (r == 0) {
            return std::min(st.view_tokens, (int) probe.n_tokens);   // exact: the record is whole blocks and all of them matched
        }

        if (probe.n_tokens >= (size_t) st.view_tokens &&
                l2_view_block_hash(tokens, nb * block, r) == st.view_tail) {
            return st.view_tokens;   // exact: the record is a prefix of the request
        }

        return (int) (nb * block);
    }

    return (int) (k * block);
}

// [peer-index] the prefix an entry shares with a request: block-exact for a peer view, whose tokens are not in RAM
int server_prompt_cache::entry_lcp(const server_prompt_cache_state & st, const server_tokens & tokens) const {
    l2_peer_probe probe;
    return l2_entry_lcp(st, tokens, probe);
}

// [index-view] does an entry start with the first n tokens of this prompt? A resident entry is compared token by
// token; a view holds one hash per block and its match is rounded down to a whole block, so a match that ends
// inside a block counts - the record was indexed that way and the tokens cannot be checked again without reading the
// file. A caller that decides on the entry's authority (a shared preamble head) needs this and not the strict
// comparison: a 2880-token view meets a 1853-token head as 1848 tokens
bool server_prompt_cache::entry_shares_prefix(const server_prompt_cache_state & st, const server_tokens & tokens,
        size_t n_tokens) const {
    if ((size_t) st.n_tokens_indexed() < n_tokens) {
        return false;
    }
    if (!st.view_indexed()) {
        return (size_t) st.prompt.tokens.get_common_prefix(tokens) >= n_tokens;
    }

    const int    lcp   = entry_lcp(st, tokens);
    const size_t block = st.view_block != 0 ? st.view_block : l2_view_block_for(st.view_tokens);

    return (size_t) lcp >= n_tokens || (size_t) lcp + block > n_tokens;
}

// [index-view] what one view costs: the state object and the vectors it owns. The RAM budget sees mapped slabs only,
// so this is the figure its cap is held against
static size_t l2_view_state_bytes(const server_prompt_cache_state & st) {
    size_t b = sizeof(server_prompt_cache_state);

    b += st.view_blocks ? sizeof(*st.view_blocks) : 0;
    b += st.prompt.tokens.capacity() * sizeof(llama_token);
    b += (st.groups.capacity() + st.draft_groups.capacity()) * sizeof(cache_group_id);
    b += st.spilled_ckpt_named.capacity() * sizeof(cache_group_id);
    b += st.spilled_checkpoints.capacity() * sizeof(common_prompt_checkpoint);
    b += st.spilled_ckpt_bytes.capacity() * sizeof(uint64_t);
    b += st.spill_path.capacity() + st.prompt.owner.capacity();

    for (const auto & s : st.sessions) {
        b += s.capacity() + sizeof(std::string);
    }

    return b;
}

// adopt a peer's record into the index, as the scan at startup would have: the header names the tokens and the groups, and the entry holds those and the peer's path. Nothing is read past the header, and nothing is written
bool server_prompt_cache::index_peer_record(const std::string & path, size_t bytes, int64_t t_last_used,
                                            std::string * why) {
    const auto     fp = cache_vfs_istream(path);
    std::istream & f  = *fp;
    uint32_t      version    = 0;
    bool          bad_header = false;

    l2_spill_index_entry idx;

    if (!f || !l2_read_header(f, path, has_mtmd, &idx, &version, &bad_header) || idx.tokens.size() == 0) {
        // a record the peer is still writing reads as no header for a moment: it is left where it is, and a later listing reads it again
        if (why != nullptr) {
            *why = !f ? "the file could not be read" : "no header, or no tokens in it yet";
        }
        return false;
    }

    bool salvaged = false;

    if (version >= L2_SPILL_VERSION_SECTIONS) {
        uint64_t record_bytes = 0;

        if (l2_read_manifest(f, path, version, idx.sections, record_bytes)) {
            idx.has_tail   = l2_find_section(idx.sections, L2_SECTION_TAIL) != nullptr;
            idx.draft_tail = l2_find_section(idx.sections, L2_SECTION_DRFT_TAIL) != nullptr;
        } else {
            // the manifest is the record's last word and a record still landing does not have one yet. A torn one is salvaged in the peer's store, where its rows are
            const cache_pack_store * salvage_in = peer_store(false);

            if (salvage_in == nullptr || !l2_salvage_grouped(path, idx, *salvage_in, state_recurrent)) {
                if (why != nullptr) {
                    *why = "no manifest, and its rows could not be salvaged from the peer's packs";
                }
                return false;
            }

            salvaged = true;
        }
    }

    if (grouped_record(idx) && peer_store(false) == nullptr) {
        // its rows are in the peer's packs and this process could not open them: indexed now it would win a match and then cannot install
        if (why != nullptr) {
            *why = "its rows are in the peer's packs, which this box could not open";
        }
        return false;
    }

    server_prompt_cache_state state;

    // [index-view] the record's token list is not kept: a view holds a hash per block of tokens and the length, and
    // materialize_view() reads the list back out of the header when the entry is picked. The bytes of a token list
    // were the whole of this index's memory (0.68 MiB at 140k tokens) and nothing of this tier budgeted them
    state.view_tokens       = (int) idx.tokens.size();
    state.view_media        = idx.tokens.has_media();
    state.view_has_mtmd     = idx.tokens.has_mtmd;
    state.view_blocks       = std::make_shared<std::array<uint64_t, 512>>();
    state.view_n_blocks     = l2_view_hash(idx.tokens, *state.view_blocks, state.view_tail, state.view_block);

    state.prompt.deep_reuse = idx.deep_reuse;
    state.prompt.delta      = idx.delta;
    state.prompt.lora       = idx.lora;

    l2_set_spilled_ckpts(state, idx.checkpoints, idx.ckpt_state_bytes, idx.ckpt_named);

    state.spill_path        = path;
    state.spill_bytes       = bytes;
    state.from_peer         = true; // a view of a file this replica does not own: never removed, never budgeted
    state.prompt.owner      = l2_owner_of(path);
    state.spilled_tail      = idx.has_tail;
    state.spilled_drft_tail = idx.draft_tail;
    state.salvaged          = salvaged;
    state.resident          = false;
    state.t_last_used       = t_last_used;

    // a peer's groups are not in our stores: the list is kept so the entry can be restored from, and no reference is taken on ids our packs never held
    state.groups       = idx.groups;
    state.draft_groups = idx.draft_groups;

    states.push_back(std::move(state));

    return true;
}

// [delta-peer] a peer said the record is on its disk and named the file: index it here now, so the lookup that
// follows finds it even when this box's own listing of the peers did not (a view the index's cap dropped keeps its
// file marked as seen, a listing that ran out of its budget, a directory this box does not list)
bool server_prompt_cache::fetch_peer_record(const std::string & path, std::string & why) {
    for (const auto & st : states) {
        if (st.from_peer && st.spill_path == path) {
            return true;   // already indexed: the lookup reads it from here
        }
    }

    uint64_t size = 0;
    if (!cache_vfs_stat(path, size) || size == 0) {
        why = "the peer serves no such file (or it is empty)";
        return false;
    }

    if (!index_peer_record(path, (size_t) size, ggml_time_us(), &why)) {
        return false;
    }

    trim_peer_index();
    trim_index_entries();

    return true;
}

// [peer-index] read a view's record header back into it. The index holds no tokens, and a restore needs them: the
// seat takes the record's prompt as its own, and the decision to restore is made on the real shared prefix. False
// when the record cannot be read now, or is no longer the one that was indexed
bool server_prompt_cache::materialize_view(server_prompt_cache_state & st) {
    if (!st.view_indexed() || !st.prompt.tokens.empty()) {
        return true;
    }

    const auto     fp = cache_vfs_istream(st.spill_path);
    std::istream & f  = *fp;
    uint32_t       version = 0;

    l2_spill_index_entry idx;

    // [delta-lazy] an entry that carries a delta record holds no window: the header read for the tokens reads the
    // record's window back too, so the seat the restore installs carries a whole record
    const auto same_delta = [](const server_delta_record_ptr & a, const server_delta_record_ptr & b) {
        return a && b && !b->window_lazy && a->id == b->id && a->n_tokens_rec == b->n_tokens_rec &&
               a->hash_rec == b->hash_rec;
    };
    bool need_delta = false;
    if (st.prompt.delta) {
        const auto r = st.prompt.delta->get();
        const auto p = st.prompt.delta->parent();
        need_delta = (r && r->window_lazy) || (p && p->window_lazy);
    }

    if (!f || !l2_read_header(f, st.spill_path, has_mtmd, &idx, &version, nullptr, !need_delta)) {
        // a record whose file is gone is said as unspill_into() says it: the caller reads the file's absence from
        // the same place and marks the entry dead rather than transient
        if (!f) {
            SRV_WRN(" - L2: cannot reopen %s\n", st.spill_path.c_str());
        }
        return false;
    }

    // the record must still be the one the index was built from: the name carries the tokens' hash, and the blocks
    // say the same thing a second time. A salvaged entry is the whole windows the store still holds, cut below the
    // length the header names: the tokens of the entry are the header's first view_tokens, and the blocks were
    // hashed over those
    if (st.salvaged ? (int) idx.tokens.size() < st.view_tokens : (int) idx.tokens.size() != st.view_tokens) {
        return false;
    }
    if ((int) idx.tokens.size() != st.view_tokens) {
        idx.tokens.keep_first((size_t) st.view_tokens);
    }

    {
        std::array<uint64_t, 512> blocks = {};
        uint64_t                  tail   = 0;
        size_t                    block  = 0;

        const size_t nb = l2_view_hash(idx.tokens, blocks, tail, block);

        if (block != st.view_block || tail != st.view_tail || nb != st.view_n_blocks || !st.view_blocks ||
                !std::equal(blocks.begin(), blocks.begin() + nb, st.view_blocks->begin())) {
            return false;
        }
    }

    // the record must still be finished: the manifest is its last word. A salvaged entry has none - the scan kept
    // the whole windows the store still held, and its tokens are the header's either way
    if (version >= L2_SPILL_VERSION_SECTIONS && !st.salvaged) {
        uint64_t record_bytes = 0;

        if (!l2_read_manifest(f, st.spill_path, version, idx.sections, record_bytes)) {
            return false;
        }
    }

    if (grouped_record(idx) && (st.from_peer ? peer_store(false) == nullptr : packs == nullptr)) {
        return false;
    }

    // the entry's tail flags were decided when it was indexed; what a restore takes from the header is the tokens
    st.prompt.tokens = std::move(idx.tokens);

    if (need_delta && idx.delta) {
        if (same_delta(st.prompt.delta->get(), idx.delta->get())) {
            st.prompt.delta->set_record(idx.delta->get());
        }
        if (same_delta(st.prompt.delta->parent(), idx.delta->parent())) {
            st.prompt.delta->set_parent(idx.delta->parent());
        }
    }

    return true;
}

// [delta-lazy] read a lazy record's window back from the file it was indexed from. The record keeps its identity:
// the id, the record's token count and its hash must be the ones the file carries, or this is another record and
// nothing is filled
bool server_prompt_cache::hydrate_delta(const std::string & path, const server_delta_record_ptr & rec) {
    if (!rec || !rec->window_lazy) {
        return true;
    }

    const auto     fp = cache_vfs_istream(path);
    std::istream & f  = *fp;
    uint32_t       version = 0;

    l2_spill_index_entry idx;

    if (!f || !l2_read_header(f, path, has_mtmd, &idx, &version, nullptr, /*lazy_delta*/ false) || !idx.delta) {
        return false;
    }

    for (const server_delta_record_ptr & full : { idx.delta->get(), idx.delta->parent() }) {
        if (!full || full->window_lazy || full->id != rec->id || full->n_tokens_rec != rec->n_tokens_rec ||
                full->hash_rec != rec->hash_rec) {
            continue;
        }
        // [delta-lazy] everything a use reads, back from the file the index read only the lookup from
        rec->body_hash   = full->body_hash;
        rec->params_key  = full->params_key;
        rec->n_stable    = full->n_stable;
        rec->seam        = full->seam;
        rec->seam_mark   = full->seam_mark;
        rec->n_seam      = full->n_seam;
        rec->single      = full->single;
        rec->cuts        = full->cuts;
        rec->window      = full->window;
        rec->n_keep      = full->n_keep;
        rec->n_drop      = full->n_drop;
        rec->n_hist      = full->n_hist;
        rec->spans       = full->spans;
        rec->window_lazy = false;
        return true;
    }

    return false;
}

// [index-view] a lookup that materialized a view leaves it as the index keeps it: a view and lazy records
void server_prompt_cache::settle_view(server_prompt_cache_state & st) {
    if (!st.spilled() || st.loading || st.writing || st.preamble) {
        return;
    }
    l2_settle_view(st, has_mtmd);
}

// [index-view] what the peers' views hold, in bytes. Read by the [mem] line and by the cap that evicts them
size_t server_prompt_cache::peer_index_bytes() const {
    size_t total = 0;

    for (const auto & st : states) {
        if (st.from_peer) {
            total += l2_view_state_bytes(st);
        }
    }

    return total;
}

// [index-view] the same figure over our own disk-only records
size_t server_prompt_cache::own_index_bytes() const {
    size_t total = 0;

    for (const auto & st : states) {
        if (!st.from_peer && st.view_indexed()) {
            total += l2_view_state_bytes(st);
        }
    }

    return total;
}

// [token-share] what the delta records the entries carry hold: each record's bytes, its window and its [delta-lazy]
// state included. A token list two records share is counted by each of them
size_t server_prompt_cache::delta_records_bytes() const {
    size_t total = 0;
    std::set<const server_delta_link *> seen;

    for (const auto & st : states) {
        if (!st.prompt.delta || !seen.insert(st.prompt.delta.get()).second) {
            continue;
        }
        if (auto r = st.prompt.delta->get()) {
            total += r->bytes();
        }
        if (auto r = st.prompt.delta->parent()) {
            total += r->bytes();
        }
    }

    return total;
}

// [peer-index] hold the views under peer_index_cap, least recently used out. A view is not pinned to anything: its
// file is the peer's, and the seat that restored it holds the tokens it took. The path is remembered with the
// record's size, so the next listing does not index the same file again - a view is re-indexed only when the peer
// rewrites the record
void server_prompt_cache::trim_peer_index() {
    // test hook: the cap in bytes, so a test with records of a few hundred tokens can reach it
    static const size_t bytes_override = [] {
        const char * e = std::getenv("LLAMA_CACHE_PEER_INDEX_BYTES");
        return e != nullptr ? (size_t) std::strtoull(e, nullptr, 10) : (size_t) 0;
    }();

    const size_t cap = bytes_override != 0 ? bytes_override : peer_index_cap;

    if (cap == 0) {
        return;
    }

    size_t total = peer_index_bytes();

    while (total > cap) {
        auto victim = states.end();

        for (auto it = states.begin(); it != states.end(); ++it) {
            if (!it->from_peer || it->loading || it->dropped || !it->prompt.delta_pins.empty()) {
                continue;
            }

            if (victim == states.end() || it->t_last_used < victim->t_last_used) {
                victim = it;
            }
        }

        if (victim == states.end()) {
            break;   // every view is held by a restore in flight: the next pass takes one
        }

        const std::string path         = victim->spill_path;
        const size_t      record_bytes = victim->spill_bytes;
        const int         n_tokens     = victim->view_tokens;

        SRV_INF(" - L2: peer index over its cap (%.1f / %.1f MiB): dropping the view of %s (%d tokens)\n",
                total / (1024.0 * 1024.0), cap / (1024.0 * 1024.0), path.c_str(), n_tokens);

        peer_evicted[path] = record_bytes;
        erase(victim);
        total = peer_index_bytes();
    }
}

// [index-view] hold our own views under own_index_cap, least recently used out. An own view is the index of a file
// this replica owns: dropping it is dropping the cached conversation, file and row groups with it, as the disk
// budget's eviction is. A record a restore holds, a write in flight, a preamble entry and one a sequence names stay
void server_prompt_cache::trim_own_index() {
    // test hook: the cap in bytes, so a test with records of a few hundred tokens can reach it
    static const size_t bytes_override = [] {
        const char * e = std::getenv("LLAMA_CACHE_OWN_INDEX_BYTES");
        return e != nullptr ? (size_t) std::strtoull(e, nullptr, 10) : (size_t) 0;
    }();

    const size_t cap = bytes_override != 0 ? bytes_override : own_index_cap;

    if (cap == 0) {
        return;
    }

    size_t total = own_index_bytes();

    while (total > cap) {
        auto victim = states.end();

        for (auto it = states.begin(); it != states.end(); ++it) {
            if (it->from_peer || !it->view_indexed() || it->resident || it->loading || it->writing || it->dropped ||
                    it->preamble || entry_held_by_sequence(it->uid) || !it->prompt.tokens.empty() ||
                    !it->prompt.delta_pins.empty()) {
                continue;   // a materialized view is a restore in flight: not a view the cap may take
            }

            if (victim == states.end() || it->t_last_used < victim->t_last_used) {
                victim = it;
            }
        }

        if (victim == states.end()) {
            break;   // every view is held by a restore in flight: the next pass takes one
        }

        const std::string path     = victim->spill_path;
        const int         n_tokens = victim->view_tokens;

        SRV_INF(" - L2: own index over its cap (%.1f / %.1f MiB): dropping the record of %s (%d tokens)\n",
                total / (1024.0 * 1024.0), cap / (1024.0 * 1024.0), path.c_str(), n_tokens);

        erase(victim);
        total = own_index_bytes();
    }
}

// [index-view] how many fixed-size views the index holds, our own and the peers'
size_t server_prompt_cache::index_entries() const {
    size_t n = 0;

    for (const auto & st : states) {
        if (st.view_indexed()) {
            n++;
        }
    }

    return n;
}

// [index-view] hold the views under a count cap, least recently used out. The cap is sized at startup from the
// byte budget and the worst-case entry, so the index never grows past count x entry size. A peer's view goes and
// the record stays; an own view goes and the record stays on disk for a later scan to index again
void server_prompt_cache::trim_index_entries() {
    static const size_t count_override = [] {
        const char * e = std::getenv("LLAMA_CACHE_INDEX_ENTRIES");
        return e != nullptr ? (size_t) std::strtoull(e, nullptr, 10) : (size_t) 0;
    }();

    const size_t cap = count_override != 0 ? count_override : index_entries_cap;

    if (cap == 0) {
        return;
    }

    size_t total = index_entries();

    while (total > cap) {
        auto victim = states.end();

        for (auto it = states.begin(); it != states.end(); ++it) {
            if (!it->view_indexed() || it->loading || it->writing || it->dropped || it->preamble ||
                    entry_held_by_sequence(it->uid) || !it->prompt.tokens.empty() ||
                    !it->prompt.delta_pins.empty()) {
                continue;   // a materialized view is a restore in flight: not a view the cap may take
            }

            if (victim == states.end() || it->t_last_used < victim->t_last_used) {
                victim = it;
            }
        }

        if (victim == states.end()) {
            break;   // every view is held by a restore in flight: the next pass takes one
        }

        const std::string path     = victim->spill_path;
        const int         n_tokens = victim->view_tokens;

        if (victim->from_peer) {
            SRV_INF(" - L2: index over its count cap (%zu / %zu): dropping the view of %s (%d tokens)\n",
                    total, cap, path.c_str(), n_tokens);
            peer_evicted[path] = victim->spill_bytes;
            erase(victim);
        } else {
            SRV_INF(" - L2: index over its count cap (%zu / %zu): dropping the view of %s (%d tokens), the record stays\n",
                    total, cap, path.c_str(), n_tokens);
            erase(victim, /*defer_unlink*/ false, /*keep_file*/ true);
        }

        total = index_entries();
    }
}

// [index-view] the group and checkpoint references an own record's header names, for a record whose view left the
// index and stayed on disk
bool server_prompt_cache::l2_unref_record(const std::string & path) {
    const auto     fp = cache_vfs_istream(path);
    std::istream & f  = *fp;
    l2_spill_index_entry idx;
    uint32_t             version = 0;

    if (!f || !l2_read_header(f, path, has_mtmd, &idx, &version, nullptr, true)) {
        return false;
    }

    if (packs) {
        for (const auto & g : idx.groups) {
            packs->unref(g);
        }
        for (const auto & g : idx.draft_groups) {
            packs->unref(g);
        }
    }

    if (packs_ckpt) {
        for (size_t i = 0; i < idx.checkpoints.size() && i < idx.ckpt_state_bytes.size() && i < idx.ckpt_named.size(); i++) {
            if (idx.ckpt_state_bytes[i] == 0) {
                continue;
            }
            const cache_group_id & g = idx.ckpt_named[i];
            if (g.hash_hi != 0 || g.hash_lo != 0) {
                packs_ckpt->unref(g);
            }
        }
    }

    return true;
}

// [index-view] the own record files on disk that no view indexes, oldest first
std::vector<std::pair<int64_t, std::string>> server_prompt_cache::l2_unindexed_records() const {
    std::set<std::string> indexed;

    for (const auto & st : states) {
        if (st.spilled() && !st.from_peer) {
            indexed.insert(std::filesystem::path(st.spill_path).lexically_normal().string());
        }
    }
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        const auto add = [&](const std::string & p) {
            if (!p.empty()) {
                indexed.insert(std::filesystem::path(p).lexically_normal().string());
            }
        };
        for (const auto & j : l2_queue) {
            add(j->path);
        }
        for (const auto & j : l2_done) {
            add(j->path);
        }
        add(l2_cur_path);
    }

    std::vector<std::pair<int64_t, std::string>> out;
    std::vector<std::string> prefixes = { std::string(L2_SPILL_PREFIX) + model_key + "-" };
    if (alias_prefixes_.size() != model_key_aliases.size()) {
        alias_prefixes_.clear();
        for (const auto & a : model_key_aliases) {
            alias_prefixes_.push_back(std::string(L2_SPILL_PREFIX) + a + "-");
        }
    }
    prefixes.insert(prefixes.end(), alias_prefixes_.begin(), alias_prefixes_.end());

    for (const auto & dir : own_dirs()) {
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
            const std::string path = entry.path().string();
            const std::string name = entry.path().filename().string();

            bool keyed = false;
            for (const auto & p : prefixes) {
                if (name.rfind(p, 0) == 0) {
                    keyed = true;
                    break;
                }
            }
            if (!keyed || name.size() <= 6 || name.compare(name.size() - 6, 6, ".spill") != 0) {
                continue;
            }
            if (indexed.count(std::filesystem::path(path).lexically_normal().string()) != 0) {
                continue;
            }

            struct stat sb;
            if (::stat(path.c_str(), &sb) != 0 || !S_ISREG(sb.st_mode)) {
                continue;
            }

            out.emplace_back((int64_t) sb.st_mtime, path);
        }
    }

    std::sort(out.begin(), out.end());
    return out;
}

bool server_prompt_cache::refresh_peers(bool force) {
    // a peer writes while this replica runs, and the record it wrote is the conversation a failover needs: one listing at startup left production reprefilling 130k tokens the peer had on disk
    if (peer_refresh_ms <= 0 || disk_dir.empty()) {
        return false;
    }

    const auto peers = peer_dirs();

    if (peers.empty()) {
        return false;
    }

    const int64_t now = ggml_time_us();

    // the rate limit is what keeps a burst of misses from stat-ing every peer file per request; a read that
    // found the file it was sent for gone is not a burst, its answer is in the listing
    if (!force && peer_listed_us > 0 && now - peer_listed_us < (int64_t) peer_refresh_ms * 1000) {
        return false;
    }

    // said before the scan: a listing that throws on one odd file must not make every later request pay to scan the same directories again
    peer_listed_us = now;

    // [loop-io] the refresh runs on the decode loop: all of its peer requests together get one budget, and what it did
    // not reach is read on a later refresh. A hung peer held the loop 78.6 s here (lu1 16:00, lu2 frozen)
    static const int64_t budget_ms = [] {
        const char * e = std::getenv("LLAMA_CACHE_PEER_REFRESH_BUDGET_MS");
        return e != nullptr ? std::max<int64_t>(10, std::atoll(e)) : (int64_t) 500;
    }();
    cache_vfs_deadline deadline(budget_ms);

    struct candidate {
        std::string path;
        size_t      bytes = 0;
        int64_t     mtime = 0;
    };

    std::vector<candidate> found;

    std::map<std::string, uint64_t> pack_sizes;
    std::set<std::string>           indexed;
    std::map<std::string, size_t>   strangers;

    // what this listing can see, per directory it completed: a view of a file the peer reaped under a deeper
    // record keeps winning the match, and every request that takes it pays a read that cannot land
    std::set<std::string> peer_present;
    std::set<std::string> listed_dirs;

    for (const auto & state : states) {
        if (state.from_peer) {
            indexed.insert(state.spill_path);
        }
    }

    const std::string prefix = std::string(L2_SPILL_PREFIX) + model_key + "-";

    for (const auto & dir : peers) {
        std::vector<cache_vfs_entry> listed;
        std::string                  lerr;

        // [shard] a local directory or another box's, listed the same way: a peer that did not answer keeps its views
        const bool ok = cache_vfs_list(dir, listed, lerr);

        for (const auto & entry : listed) {
            const std::string name = entry.name;
            const std::string path = l2_join(dir, name);

            // the peers' packs and journals: what the read-only stores were opened over, and what says they are behind the peer
            if (name.rfind("pkp-", 0) == 0 || name.rfind("pkc-", 0) == 0) {
                pack_sizes[path] = entry.size;
                continue;
            }

            if (l2_record_prefix(name, prefix).empty() || name.size() < 6 || name.compare(name.size() - 6, 6, ".spill") != 0) {
                // l2p-<key>-<n_tokens>-<hash>.spill
                const size_t hash_at = name.rfind('-');
                const size_t n_at    = hash_at == std::string::npos || hash_at == 0 ? std::string::npos : name.rfind('-', hash_at - 1);
                if (name.rfind(L2_SPILL_PREFIX, 0) == 0 && n_at != std::string::npos && n_at > strlen(L2_SPILL_PREFIX) &&
                        name.compare(name.size() - 6, 6, ".spill") == 0) {
                    strangers[name.substr(strlen(L2_SPILL_PREFIX), n_at - strlen(L2_SPILL_PREFIX))]++;
                }
                continue;
            }

            peer_present.insert(path);

            if (indexed.count(path) != 0) {
                continue;
            }

            // [peer-index] a view the cap dropped is not indexed again while the record is the one it was: the
            // peer rewriting it - a new size under the same name - makes it a candidate again
            const auto ev = peer_evicted.find(path);
            if (ev != peer_evicted.end()) {
                if (ev->second == (uint64_t) entry.size) {
                    continue;
                }
                peer_evicted.erase(ev);
            }

            candidate c;
            c.path  = path;
            c.bytes = (size_t) entry.size;
            c.mtime = entry.mtime;
            found.push_back(std::move(c));
        }

        if (ok) {
            listed_dirs.insert(std::filesystem::path(dir).lexically_normal().string());
        }
    }

    // a peer on another key is silent otherwise: every conversation moved from it re-prefills and nothing says why.
    // Said when the set of keys changes, not on every refresh
    {
        std::string keys;
        std::string which;
        for (const auto & [key, count] : strangers) {
            keys  += key + ",";
            which += (which.empty() ? "" : ", ") + key + " (" + std::to_string(count) + ")";
        }
        if (keys != peer_stranger_keys) {
            peer_stranger_keys = keys;
            if (!strangers.empty()) {
                SRV_WRN(" - L2: peer records under another model or geometry: not read (%s; this box reads %s)\n",
                        which.c_str(), model_key.c_str());
            }
        }
    }

    // a directory this listing walked completely and did not hold the file in: the peer unlinked it, and the
    // view of it is worth nothing here. Directories the listing could not walk are left alone, with their views
    size_t n_gone = 0;

    for (auto it = states.begin(); it != states.end();) {
        if (!it->from_peer) {
            ++it;
            continue;
        }

        const std::string dir_of = std::filesystem::path(it->spill_path).parent_path().lexically_normal().string();

        if (listed_dirs.count(dir_of) == 0 || peer_present.count(it->spill_path) != 0) {
            ++it;
            continue;
        }

        SRV_INF(" - L2: peer refresh: %s is gone - dropping the view of it\n", it->spill_path.c_str());
        it = erase(it);
        n_gone++;
    }

    // [peer-index] an evicted record the peer removed leaves the mark too: a mark of a file that is gone would
    // grow with every record the peer ever wrote, and nothing would ever clear it
    for (auto it = peer_evicted.begin(); it != peer_evicted.end();) {
        const std::string dir_of = std::filesystem::path(it->first).parent_path().lexically_normal().string();

        if (listed_dirs.count(dir_of) != 0 && peer_present.count(it->first) == 0) {
            it = peer_evicted.erase(it);
            continue;
        }

        ++it;
    }

    // the packs first: a record indexed below names groups, and the store has to be able to read them
    bool   packs_changed = false;
    size_t n_groups      = 0;

    if (pack_sizes != peer_pack_sizes) {
        peer_pack_sizes = pack_sizes;
        refresh_peer_stores(n_groups);
        packs_changed = true;
    }

    // oldest first, so insertion order and t_last_used agree with the order index_disk() builds its list in
    std::sort(found.begin(), found.end(),
              [](const candidate & a, const candidate & b) { return a.mtime < b.mtime; });

    size_t n_new        = 0;
    size_t n_bytes      = 0;
    size_t n_unreadable = 0;

    for (size_t i = 0; i < found.size(); ++i) {
        // newest last: a record the peer wrote a moment ago is the most recently used entry there is
        if (index_peer_record(found[i].path, found[i].bytes, now - (int64_t) (found.size() - i))) {
            n_new++;
            n_bytes += found[i].bytes;
        } else {
            n_unreadable++;
        }
    }

    // [peer-index] the views the cap allows: the rest go, least recently used first
    trim_peer_index();
    trim_index_entries();

    // [serve-pending] a record indexed above was written after the packs were snapshotted: a box flushing on its way
    // down writes the rows and the checkpoint states first and the record last, and the read of the record waits for
    // exactly that gap. One more look at the journals, so what the record names can be read back now
    if (n_new > 0) {
        size_t n_late = 0;
        refresh_peer_stores(n_late);
        n_groups += n_late;
    }

    if (n_new > 0 || packs_changed || n_gone > 0) {
        SRV_INF(" - L2: peer refresh: %zu new record%s indexed (%.3f MiB), %zu unreadable, %zu vanished, %zu group%s read back from the packs, in %.1f ms\n",
                n_new, n_new == 1 ? "" : "s", n_bytes / (1024.0 * 1024.0), n_unreadable, n_gone,
                n_groups, n_groups == 1 ? "" : "s", (ggml_time_us() - now) / 1000.0);
    }

    return n_new > 0 || n_gone > 0;
}

void server_prompt_cache::refresh_peers_for(const server_tokens & tokens_new, const std::string & owner_hint) {
    // [shard] a released conversation that comes back here is this box's to write again
    if (!released.empty()) {
        released.erase(std::remove_if(released.begin(), released.end(), [&](const auto & r) {
            return tokens_new.size() > r.second.size() && tokens_new.get_common_prefix(r.second) >= r.second.size();
        }), released.end());
    }

    if (peer_refresh_ms <= 0 || disk_peers.empty()) {
        return;
    }

    const int64_t now = ggml_time_us();

    // [shard] a router that names the owner has looked already: its word replaces the rate limit
    const bool hinted = !owner_hint.empty() && std::any_of(disk_peers.begin(), disk_peers.end(),
            [&](const std::string & d) { return cache_vfs_base(d) == owner_hint; });

    if (!owner_hint.empty() && !hinted) {
        SRV_WRN(" - L2: X-Cache-Owner %s is not a --cache-tier-peer-url of this box\n", owner_hint.c_str());
    }

    // the rate limit comes first: a burst of requests must not pay even for the comparison below
    if (!hinted && peer_listed_us > 0 && now - peer_listed_us < (int64_t) peer_refresh_ms * 1000) {
        return;
    }

    // the cheap question, without the scoring and the lines find_better() logs: how far does the best entry here reach into the request
    int lcp_best = 0;

    // [peer-index] the request's blocks, only if a peer view is compared
    l2_peer_probe probe;

    for (const auto & state : states) {
        if (state.dropped || state.broken) {
            continue;
        }

        lcp_best = std::max(lcp_best, l2_entry_lcp(state, tokens_new, probe));
    }

    const int window    = group_tokens > 0 ? group_tokens : 1;
    const int shortfall = (int) tokens_new.size() - lcp_best;

    if (lcp_best == 0 || shortfall > window) {
        refresh_peers(hinted);
    }
}

// unlink one file of this tier, unless it is not ours. A peer's directory is read end to end and never written:
// every path that drops a record goes through here, so a new one cannot delete a peer's file by forgetting the
// check. Returns false, and leaves the file where it is, when the path is outside disk_dir
bool server_prompt_cache::unlink_own(const std::string & path, const char * why) {
    if (path.empty()) {
        return false;
    }

    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();

    bool own = false;
    for (const auto & dir : own_dirs()) {
        std::error_code eq;
        if (!parent.empty() && std::filesystem::equivalent(parent, dir, eq)) {
            own = true;
            break;
        }
    }

    if (!own) {
        SRV_WRN(" - L2: not removing %s: it is not in this replica's directories (%s)\n", path.c_str(), why);
        return false;
    }

    if (std::remove(path.c_str()) != 0) {
        return false;
    }

    return true;
}

// a positive byte/duration cap from the environment, the default when unset or not a positive number
static size_t l2_env_positive(const char * name, size_t def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return def;
    }
    char * end = nullptr;
    const unsigned long long x = std::strtoull(v, &end, 10);
    return end != v && x > 0 ? (size_t) x : def;
}

// spill files deliberately survive a clean shutdown: they are named after the model and the prompt, so
// the next server on this disk_dir can find and reuse them. entries dropped during normal operation
// still unlink their file where they are dropped, see erase()
server_prompt_cache::server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, std::string disk_dir,
        int64_t limit_disk_mib) {
    // --cache-ram 0 with a disk directory is the disk tier on its own, where no entry may hold RAM: 0 and -1
    // (no limit) can no longer both mean limit_size = 0
    this->ram_tier     = limit_size_mib != 0;
    this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : (size_t) limit_size_mib);
    this->limit_tokens = limit_tokens;
    this->disk_dir     = std::move(disk_dir);
    this->limit_disk   = 1024ull*1024ull*(limit_disk_mib < 0 ? 0 : (size_t) limit_disk_mib);
    // [pipeline-memory] the caps these structures are bounded by, tunable for tests and boxes
    fwd_bytes_cap            = l2_env_positive("LLAMA_CACHE_FWD_BYTES", fwd_bytes_cap);
    fwd_window_us            = (int64_t) l2_env_positive("LLAMA_CACHE_FWD_WINDOW_S", (size_t) (fwd_window_us / 1000000)) * 1000000;
    ingest_done_max          = l2_env_positive("LLAMA_SERVER_INGEST_QUEUE_MAX", ingest_done_max);
    owner_now_cap_bytes      = l2_env_positive("LLAMA_CACHE_OWNER_NOW_BYTES", owner_now_cap_bytes);
    sessions_entry_cap_bytes = l2_env_positive("LLAMA_CACHE_SESSIONS_ENTRY_BYTES", sessions_entry_cap_bytes);
    sessions_cap_bytes       = l2_env_positive("LLAMA_CACHE_SESSIONS_BYTES", sessions_cap_bytes);
    sessions_log_cap_bytes   = l2_env_positive("LLAMA_CACHE_SESSIONS_LOG_BYTES", sessions_log_cap_bytes);
    side_log_max_bytes       = l2_env_positive("LLAMA_CACHE_SIDE_LOG_BYTES", side_log_max_bytes);
}

void server_prompt_cache::release_retry_add(const std::string & owner, const std::string & name) {
    std::lock_guard<std::mutex> lk(release_retry_mtx);
    const int64_t now = ggml_time_us();
    release_retry.push_back({ owner, name, now + 5ll * 1000 * 1000, now, 0 });
    if (!release_retry_thr.joinable()) {
        release_retry_thr = std::thread([this]() {
            std::unique_lock<std::mutex> lk(release_retry_mtx);
            while (!release_retry_stop) {
                const int64_t t = ggml_time_us();
                for (auto it = release_retry.begin(); it != release_retry.end();) {
                    if (it->next_us > t) {
                        ++it;
                        continue;
                    }
                    const release_retry_entry e = *it;
                    lk.unlock();
                    int         status = 0;
                    std::string reply, err;
                    const std::vector<std::pair<const void *, size_t>> body = { { e.name.data(), e.name.size() } };
                    const bool ok = cache_vfs_post(cache_vfs_base(e.owner), "/cache/v1/release", body, status, reply, err) &&
                                    status == 200;
                    lk.lock();
                    if (ok || t - e.first_us > 3600ll * 1000 * 1000) {
                        SRV_INF(" - L2: %s %s %s after %d retries\n", e.owner.c_str(), ok ? "released" : "never released",
                                e.name.c_str(), e.tries + 1);
                        it = std::find_if(release_retry.begin(), release_retry.end(), [&](const release_retry_entry & r) {
                            return r.owner == e.owner && r.name == e.name;
                        });
                        if (it != release_retry.end()) {
                            it = release_retry.erase(it);
                        }
                        continue;
                    }
                    it = std::find_if(release_retry.begin(), release_retry.end(), [&](const release_retry_entry & r) {
                        return r.owner == e.owner && r.name == e.name;
                    });
                    if (it != release_retry.end()) {
                        it->tries++;
                        it->next_us = t + std::min<int64_t>(60, 5ll << std::min(it->tries, 4)) * 1000 * 1000;
                        ++it;
                    }
                }
                release_retry_cv.wait_for(lk, std::chrono::seconds(5));
            }
        });
    }
}

server_prompt_cache::~server_prompt_cache() {
    if (release_retry_thr.joinable()) {
        {
            std::lock_guard<std::mutex> lk(release_retry_mtx);
            release_retry_stop = true;
        }
        release_retry_cv.notify_all();
        release_retry_thr.join();
    }
    // let the writes in flight land, then stop the writer: a stop past its bound abandons the write it still holds
    if (l2_thread.joinable()) {
        wait_writes(stop_deadline_us);
        {
            std::lock_guard<std::mutex> lk(l2_mtx);
            l2_stop = true;
        }
        l2_cv.notify_all();
        l2_thread.join();
    }
#if !defined(_WIN32)
    if (key_lock_fd >= 0) {
        close(key_lock_fd);
    }
    if (key_lock_fd_legacy >= 0) {
        close(key_lock_fd_legacy);
    }
#endif
}

// [session-release] a save skipped because an entry already holds the prompt leaves the conversation in that entry
void server_prompt_cache::absorb_sessions(const server_prompt & prompt) {
    if (prompt.sessions.empty()) {
        return;
    }
    for (auto & state : states) {
        if (state.dropped || !state.resident || state.writing) {
            continue;
        }
        if (entry_shares_prefix(state, prompt.tokens, prompt.tokens.size()) &&
                are_lora_equal(state.prompt.lora, prompt.lora)) {
            entry_add_sessions(state, prompt.sessions);
        }
    }
}

bool server_prompt_cache::contains(const server_prompt & prompt) const {
    for (const auto & state : states) {
        // a disk-only index entry does not hold the state in RAM: a save is still worth it; one being
        // written holds no buffers either, and one on its way out is not the cache holding this prompt
        if (state.dropped || !state.resident || state.writing) {
            continue;
        }

        if (entry_shares_prefix(state, prompt.tokens, prompt.tokens.size()) && are_lora_equal(state.prompt.lora, prompt.lora)) {
            return true;
        }
    }

    return false;
}

bool server_prompt_cache::uid_on_disk(uint64_t uid) const {
    if (uid == 0) {
        return false;
    }
    for (const auto & state : states) {
        if (state.uid != uid) {
            continue;
        }
        if (state.writing) {
            return true;   // its write lands in the wait_writes() the spill below does
        }
        if (state.dropped || state.broken) {
            return false;
        }
        if (state.spilled()) {
            std::error_code ec;
            return std::filesystem::exists(state.spill_path, ec) && !ec;
        }
        return state.resident;   // resident and not yet spilled: spill_all() writes it
    }
    return false;
}

// the bytes a fresh buffer of `n` maps: the state-buf pool rounds a new slab to 64 MiB for a big state and to
// 2 MiB otherwise, so this is what an entry about to be allocated will add to the tier's mapped size
static size_t l2_slab_bytes(size_t n) {
    if (n == 0) {
        return 0;
    }
    const size_t unit = n >= (256ull<<20) ? (64ull<<20) : (2ull<<20);
    return (n + unit - 1) / unit * unit;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft,
                                                        bool refuse_when_full, bool preamble) {
    // first check if the current state is contained fully in the cache. A preamble entry is wanted even then: a
    // conversation that holds the same tokens serves them only through a checkpoint it may lose
    if (!preamble && contains(prompt)) {
        SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
        absorb_sessions(prompt);
        return nullptr;
    }

    if (!ram_tier) {
        // --cache-ram 0: no entry may hold RAM here. What the disk tier keeps is the write-through files and the
        // index of them, and a conversation the caller cannot write through is one it keeps in its own cells
        SRV_TRC("%s", " - the RAM tier is off (--cache-ram 0): a resident entry is refused\n");
        return nullptr;
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size   = 0;
    size_t checkpoints_mapped = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size   += ckpt->size();
        checkpoints_mapped += ckpt->data_tgt.capacity() + ckpt->data_dft.capacity() + ckpt->data_spec.capacity();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    std::vector<std::string> sessions = prompt.sessions;
    if (!preamble) {
        supersede_contained(prompt, &sessions);
    }

    if (limit_size > 0) {
        // make room before allocating, measured as the slabs the tier maps: a buffer's capacity is what RSS sees
        // and its size() can be a fraction of it. A spill frees nothing until its file lands, so its bytes count as
        // pending, and the pending queue has a bound: past it there is no room left to make
        const size_t state_mapped_new = l2_slab_bytes(state_size_tgt) + l2_slab_bytes(state_size_dft) + checkpoints_mapped;

        make_room(state_mapped_new);

        // [keep] the save this one precedes has a restore waiting for an entry of this tier: evicting that entry to
        // make room for the save is the save undoing the restore (#34873). When it is what stood in the way, the
        // save is skipped - the conversation keeps its cells - rather than the restore's entry taken
        if (keep_entry != nullptr && size_mapped() + state_mapped_new > limit_size + pending_release_cap() &&
                keep_mapped_bytes > 0 &&
                size_mapped() + state_mapped_new - keep_mapped_bytes <= limit_size + pending_release_cap()) {
            SRV_INF(" - prompt cache: keeping the %d-token entry a restore is about to read: the save of %d tokens is skipped\n",
                    keep_tokens, (int) prompt.tokens.size());
            keep_refused_save = true;
            return nullptr;
        }

        // the writer is behind and the tier is full of entries waiting for it: one more would only grow the
        // backlog. The caller keeps its conversation out of the cache (its cells stay in the pool) unless it
        // has no other way to keep it
        if (refuse_when_full && size_mapped() + state_mapped_new > limit_size + pending_release_cap()) {
            size_t b_data = 0, b_ckpt = 0, b_n = 0, b_n_res = 0;
            mapped_breakdown(b_data, b_ckpt, b_n, b_n_res);

            SRV_WRN(" - prompt cache is full: %.3f MiB mapped under a %.3f MiB limit, %.3f MiB waiting for the disk - "
                    "refusing a %.3f MiB entry (%zu entries, %zu resident; %.3f MiB state + %.3f MiB checkpoints)\n",
                    size_mapped() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0),
                    pending_release_bytes() / (1024.0 * 1024.0), state_mapped_new / (1024.0 * 1024.0),
                    b_n, b_n_res, b_data / (1024.0 * 1024.0), b_ckpt / (1024.0 * 1024.0));
            return nullptr;
        }
    }

    common_state_buf state_data_tgt;
    common_state_buf state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const common_state_buf_full &) {
        SRV_WRN("%s", " - the state arena has no room for this entry now: it goes to disk instead\n");
        return nullptr;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens              =*/ prompt.tokens.clone(),
            /*.checkpoints         =*/ prompt.checkpoints,
            /*.lora                =*/ prompt.lora,
            /*.pinned_n_tokens     =*/ prompt.pinned_n_tokens,
            /*.delta_pins          =*/ prompt.delta_pins,
            /*.preamble_pin        =*/ prompt.preamble_pin,
            /*.turn_start_n_tokens =*/ prompt.turn_start_n_tokens,
            /*.deep_reuse          =*/ prompt.deep_reuse,
            // [shard] --cache-tier-peer-whole: the entry keeps its owner, so its eviction is forwarded, not written here
            /*.owner               =*/ peer_whole ? prompt.owner : std::string(),
        },
        /*.data        =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
        /*.spill_path  =*/ {},
        /*.spill_bytes =*/ 0,
        /*.resident    =*/ true,
        /*.t_last_used =*/ ggml_time_us(),
        /*.uid         =*/ 0,
        /*.writing     =*/ false,
        /*.write_release =*/ false,
        /*.degrade_level =*/ 0,
        /*.spilled_checkpoints =*/ {},
        /*.spilled_ckpt_bytes  =*/ {},
    });

    states.back().prompt.batch        = prompt.batch;
    states.back().prompt.retention    = prompt.retention;
    states.back().prompt.t_unsaved_ms = prompt.t_unsaved_ms > 0 ? prompt.t_unsaved_ms : ggml_time_ms();
    states.back().prompt.delta        = prompt.delta;
    states.back().sessions            = std::move(sessions);
    entry_sessions_trim(states.back(), false);
    sessions_trim_global();

    if (preamble) {
        states.back().preamble = true;

        // one flagged entry per client version is the working set; an older version's prefix ages out normally
        int n_flagged = 0;
        for (const auto & st : states) {
            n_flagged += st.preamble ? 1 : 0;
        }
        while (n_flagged > std::max(1, n_preamble_max)) {
            auto oldest = states.end();
            for (auto it = states.begin(); it != states.end(); ++it) {
                if (it->preamble && &*it != &states.back() && (oldest == states.end() || it->t_last_used < oldest->t_last_used)) {
                    oldest = it;
                }
            }
            if (oldest == states.end()) {
                break;
            }
            oldest->preamble = false;
            n_flagged--;
            save_preamble_list();
            SRV_INF(" - L2: the preamble entry of %d tokens is the oldest of %d: it ages like a conversation now\n",
                    oldest->prompt.n_tokens(), n_preamble_max + 1);
        }
    }

    return &states.back();
}

bool server_prompt_cache::has_preamble(const server_tokens & tokens, const std::vector<std::string> * sessions) {
    for (auto & st : states) {
        if (st.preamble && !st.dropped && !st.broken && st.n_tokens_indexed() == (int) tokens.size()
                && entry_lcp(st, tokens) == (int) tokens.size()) {
            st.t_last_used = ggml_time_us();
            entry_add_sessions(st, sessions != nullptr && !sessions->empty() ? *sessions
                                                                            : std::vector<std::string> { "*" });
            return true;
        }
    }
    return false;
}

void server_prompt_cache::supersede_contained(const server_prompt & prompt, std::vector<std::string> * sessions_out) {
    l2_peer_probe probe;

    for (auto it = states.begin(); it != states.end();) {
        // a preamble entry is the head every conversation of a client shares: a longer one never replaces it
        if (it->preamble) {
            ++it;
            continue;
        }

        // the entry a restore is about to read stays whatever this save contains (#34873)
        if (is_keep(*it) || !it->prompt.delta_pins.empty()) {
            ++it;
            continue;
        }

        // [shutdown-flush] an entry a sequence holds by uid is that sequence's only copy: not superseded
        if (entry_held_by_sequence(it->uid)) {
            ++it;
            continue;
        }

        // a view has no token list to compare: the blocks answer for an entry this prompt covers whole, which is the
        // only case where an entry is superseded; a peer's view matches no own prompt and stays, the record is the
        // peer's to keep and its index is not this conversation's copy
        const int len = l2_entry_lcp(*it, prompt.tokens, probe);

        if (len == it->n_tokens_indexed() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            if (sessions_out != nullptr) {
                server_sessions_union(*sessions_out, it->sessions);
            }
            if (it->writing && !it->spilled()) {
                // the write is still running and there is no file yet: this entry is the only thing that will ever
                // name the one on its way, and the row groups its writer thread appends are named by nothing else.
                // Erasing it here makes the write an orphan the moment it lands - the file is unlinked, the groups
                // sit at zero references - so the copy was wear nothing asked for. Every other picker of a victim
                // (lru_find_inactive_first, trim_disk, release_superseded) passes a writing entry by; this loop is
                // the one that did not. It goes on the next pass, when its file exists and the branch below keeps it
                SRV_TRC(" - keeping the entry of %d tokens with its write still in flight\n", len);
                ++it;
                continue;
            }

            if (it->spilled()) {
                // not gone for good yet: the longer snapshot that supersedes it reaches disk at the next
                // mirror or eviction, and until then this file is the only copy a crash leaves. it stays as
                // a disk-only index entry; spill() of the longer one releases it (release_superseded)
                SRV_TRC(" - keeping the file of obsolete cached prompt with length %d as a disk-only index entry\n", len);
                it->data = {};
                it->prompt.checkpoints.clear();
                it->prompt.pinned_n_tokens.clear();
                it->prompt.delta_pins.clear();
                it->prompt.turn_start_n_tokens.clear();
                it->resident = false;
                // [index-view] a restore in flight still reads the tokens; otherwise the file is the state
                if (!it->loading) {
                    l2_state_view(*it);
                }
                ++it;
                continue;
            }

            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = erase(it);
        } else {
            ++it;
        }
    }
}

server_prompt_cache_state * server_prompt_cache::adopt(const server_prompt & prompt, common_state_buf main, common_state_buf drft) {
    if (main.empty()) {
        return nullptr;
    }

    // the entry alloc() would refuse, from bytes that are already mapped: the caller keeps its own reference, so
    // nothing here depends on the write that follows landing
    if (contains(prompt)) {
        absorb_sessions(prompt);
        return nullptr;
    }

    std::vector<std::string> sessions = prompt.sessions;
    supersede_contained(prompt, &sessions);

    states.push_back({
        /*.prompt =*/ {
            /*.tokens              =*/ prompt.tokens.clone(),
            /*.checkpoints         =*/ prompt.checkpoints,
            /*.lora                =*/ prompt.lora,
            /*.pinned_n_tokens     =*/ prompt.pinned_n_tokens,
            /*.delta_pins          =*/ prompt.delta_pins,
            /*.preamble_pin        =*/ prompt.preamble_pin,
            /*.turn_start_n_tokens =*/ prompt.turn_start_n_tokens,
            /*.deep_reuse          =*/ prompt.deep_reuse,
        },
        /*.data        =*/ {
            /*.main =*/ std::move(main),
            /*.drft =*/ std::move(drft),
        },
        /*.spill_path  =*/ {},
        /*.spill_bytes =*/ 0,
        /*.resident    =*/ true,
        /*.t_last_used =*/ ggml_time_us(),
        /*.uid         =*/ 0,
        /*.writing     =*/ false,
        /*.write_release =*/ false,
        /*.degrade_level =*/ 0,
        /*.spilled_checkpoints =*/ {},
        /*.spilled_ckpt_bytes  =*/ {},
    });

    states.back().sessions = std::move(sessions);
    entry_sessions_trim(states.back(), false);
    sessions_trim_global();

    return &states.back();
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (disk) {
        disk->save(state);
    }
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    save_to_disk(states.front());
    states.pop_front();
}

// the depth an entry can serve this request from, which is what a match is worth - not its common prefix.
// for per-token-row models every prefix is a state; for a recurrent or hybrid one the state lives at ONE
// position, so an entry the request has not passed resumes only at a checkpoint whose bytes are there
static int l2_restorable_depth(const server_prompt_cache_state & st, int lcp, bool state_recurrent) {
    if (!state_recurrent || lcp >= st.n_tokens_indexed()) {
        return lcp; // the request reaches (or passes) the tip: the entry's own state is the resume point
    }

    int depth = 0;

    for (const auto & ckpt : st.prompt.checkpoints) {
        if ((int) ckpt->n_tokens > depth && (int) ckpt->n_tokens <= lcp) {
            depth = (int) ckpt->n_tokens;
        }
    }

    // an entry indexed from a file has no checkpoint objects. these are the ones its file carries the state of -
    // index_disk() dropped the metadata of any checkpoint whose bytes the file does not have, precisely because
    // an object with an empty buffer is worse than no object
    for (const auto & ckpt : st.spilled_checkpoints) {
        if ((int) ckpt.n_tokens > depth && (int) ckpt.n_tokens <= lcp) {
            depth = (int) ckpt.n_tokens;
        }
    }

    return depth;
}

int server_prompt_cache::restorable_depth(const server_prompt_cache_state & state, int lcp) const {
    return l2_restorable_depth(state, lcp, state_recurrent);
}

bool l2_keep_candidate(size_t entry_tokens, int lcp, int restorable, bool state_recurrent) {
    if (entry_tokens == 0) {
        return false;
    }

    // don't trash large prompts - but not one a recurrent request can resume from. the keep fraction asks
    // how much of the entry survives, not whether it carries a checkpoint at or below where the request
    // diverges; a long entry with a usable state near its head (a preamble state at the start of a long
    // conversation) skipped here leaves a stateless entry to win the match at depth 0 and be refused by
    // load(), re-prefilling the whole prompt from zero
    const float f_keep = float(lcp) / entry_tokens;

    return f_keep >= 0.25f || (state_recurrent && restorable > 0);
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, int & lcp, l2_choice * out) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    // the depth the slot's own prompt can serve from. -1 for an empty slot, where an entry wins even holding
    // nothing below the tip - load() still refuses those, and the refusal is the line that says why (see below).
    // A recurrent state lives at one position: below its tip the seat resumes only at a checkpoint
    int restorable_best = is_empty ? -1 : lcp;
    if (!is_empty && state_recurrent && lcp < (int) prompt.tokens.size()) {
        restorable_best = 0;
        for (const auto & ckpt : prompt.checkpoints) {
            if ((int) ckpt->n_tokens > restorable_best && (int) ckpt->n_tokens <= lcp) {
                restorable_best = (int) ckpt->n_tokens;
            }
        }
    }

    // on equal depth the seat keeps its own state: a swap would save it and install the same depth back
    bool best_is_seat = !is_empty;

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // the closest entry by common prefix, thresholds aside: named in the log when a long prompt misses, so a
    // re-prefill can be read for its cause (a head that changed, a prefix that is only a fraction of the
    // entry, an entry that is not there) instead of guessed (measured: five re-prefills over 100k tokens in
    // one evening and only one of them explained by a line in the log)
    size_t n_closest    = 0;
    int    lcp_closest  = -1;

    // [peer-index] the request's own blocks, built the first time a peer view is compared and not before
    l2_peer_probe probe;

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (it->dropped || lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7d, skipping, other lora config\n", it->n_tokens_indexed());
            continue;
        }

        // a record that names rows the store does not hold cannot install: it is not a match, and taking it would
        // evict a resident for a restore that fails
        if (it->broken) {
            continue;
        }

        // [restore-slice] a record a seat is installing right now is not a candidate for a second seat. Its hold ends
        // when that install commits, and committing a resident record moves its prompt into the seat and frees the
        // entry - an install started here would go on reading one that no longer exists. In the one-call shape the
        // two installs could never overlap, so this is the same outcome it had: the second request prefills. A
        // record whose write is still in flight is a candidate: its own hold is not an install's, and the restore
        // waits in unspill() for the write to land
        if (it->held_by_install_or_read()) {
            continue;
        }

        // [session-release] a record of a session whose release is pending: it landed after that release named it,
        // and the release poll drops it - a request in between must not restore from what is about to go
        if (entry_releasing(*it)) {
            continue;
        }

        const int lcp_cur = l2_entry_lcp(*it, tokens_new, probe);

        if (lcp_cur > lcp_closest) {
            lcp_closest = lcp_cur;
            n_closest   = it->n_tokens_indexed();
        }

        const float f_keep_cur = float(lcp_cur) / it->n_tokens_indexed();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        const int restorable_cur = l2_restorable_depth(*it, lcp_cur, state_recurrent);

        SRV_TRC("   - prompt with length %7d, lcp = %7d, resume = %7d, f_keep = %.3f, f_sim = %.3f\n",
                it->n_tokens_indexed(), lcp_cur, restorable_cur, f_keep_cur, f_sim_cur);

        if (!l2_keep_candidate(it->n_tokens_indexed(), lcp_cur, restorable_cur, state_recurrent)) {
            continue;
        }

        if (restorable_cur < restore_min_tokens) {
            continue;
        }

        if (state_recurrent) {
            // rank by the depth the entry can serve from: the keep fraction asks how much of the *entry*
            // survives, which says nothing about how much of the *request* is already computed. On equal depth
            // the wider overlap wins, so two pure prefixes of different lengths still resolve to the longer one.
            // A view's lcp is a lower bound rounded down to a block, so there the overlap is what separates an
            // entry that resumes at the depth from one whose block matches but whose tokens diverge inside it:
            // the exact lcp after materialize decides which install happens. Among entries of equal overlap the
            // smaller install wins: a 224k conversation with a checkpoint at the same depth as a short entry's tip
            // resumes alike and reads many times the bytes
            const bool smaller = it_best != states.cend() && it->n_tokens_indexed() < it_best->n_tokens_indexed();
            const bool same    = it_best == states.cend() || it->n_tokens_indexed() == it_best->n_tokens_indexed();
            const bool wider   = f_sim_best < f_sim_cur;
            const bool view    = it->view_indexed() || (it_best != states.cend() && it_best->view_indexed());
            const bool better  = view ? wider : (smaller || (same && wider));

            if (restorable_cur > restorable_best
                    || (restorable_cur == restorable_best && !best_is_seat && better)) {
                restorable_best = restorable_cur;
                f_keep_best     = f_keep_cur;
                f_sim_best      = f_sim_cur;
                lcp             = lcp_cur;
                best_is_seat    = false;

                it_best = it;
            }

            continue;
        }

        // more of the new prompt reused (f_sim) at no worse a keep fraction is a better entry. the keep
        // comparison must admit EQUALITY: every entry that is a pure prefix of the conversation has
        // f_keep = 1.0, and with a strict test the first such entry the list happened to hold won for
        // good - measured: an 83,701-token state restored while a 112,122-token one sat in the cache
        if (f_keep_best <= f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f, resume = %d\n", f_keep_best, f_sim_best, restorable_best);
    } else if (tokens_new.size() >= 4096 && lcp < lcp_closest) {
        // a prompt served from its own seat is not a miss: the seat's prefix is at least as long as any entry's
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

    if (out != nullptr) {
        if (it_best != states.cend()) {
            out->taken        = true;
            out->entry_tokens = it_best->n_tokens_indexed();
            out->lcp          = lcp;
            out->reuse        = l2_restorable_depth(*it_best, lcp, state_recurrent);
            out->f_keep       = f_keep_best;
            out->f_sim        = f_sim_best;
        } else if (lcp_closest > 0) {
            // the closest entry and the numbers that refused it: the same pair the log line above carries,
            // so "nothing was picked" arrives with its reason instead of a bare zero
            out->entry_tokens = (int) n_closest;
            out->lcp          = lcp_closest;
            out->f_keep       = n_closest > 0 ? float(lcp_closest) / n_closest : 0.0f;
            out->f_sim        = float(lcp_closest) / tokens_new.size();
        }
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, int32_t n_ctx_slot) const {
    int lcp = 0;
    if (find_better(prompt, tokens_new, lora_new, lcp) != states.cend()) {
        return true;
    }

    // the upstream disk cache (--cache-disk) is refused at startup in this fork, so `disk` stays null here
    const float f_keep = prompt.tokens.size() > 0 ? float(lcp) / prompt.tokens.size() : -1.0f;
    return disk && !lora_should_clear_cache(disk->lora, lora_new) && disk->has_better(tokens_new, lcp, n_ctx_slot, f_keep);
}

const server_prompt_cache_state * server_prompt_cache::find(const server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new) const {
    int lcp = 0;

    const auto it = find_better(prompt, tokens_new, lora_new, lcp);

    return it == states.end() ? nullptr : &*it;
}

// [anti-churn] the waiting-prefix touch: the ranking find_better applies to an empty seat (a request that has
// not landed yet), without its trace lines - this is asked for every queued request
bool server_prompt_cache::touch_for(const server_tokens & tokens_new, const server_lora_id & lora_new) {
    if (tokens_new.empty() || states.empty()) {
        return false;
    }

    float f_keep_best     = -1.0f;
    float f_sim_best      = 0.0f;
    int   restorable_best = -1;
    auto  best            = states.end();

    // [peer-index] the request's blocks, only if a peer view is compared
    l2_peer_probe probe;

    for (auto it = states.begin(); it != states.end(); ++it) {
        if (it->dropped || it->broken || it->loading || lora_should_clear_cache(it->prompt.lora, lora_new)) {
            continue;
        }
        const int   lcp        = l2_entry_lcp(*it, tokens_new, probe);
        const float f_keep_cur = float(lcp) / it->n_tokens_indexed();
        const float f_sim_cur  = float(lcp) / tokens_new.size();
        const int   restorable = l2_restorable_depth(*it, lcp, state_recurrent);
        if (!l2_keep_candidate(it->n_tokens_indexed(), lcp, restorable, state_recurrent) ||
                restorable < restore_min_tokens) {
            continue;
        }
        if (state_recurrent) {
            if (restorable > restorable_best) {
                restorable_best = restorable;
                best            = it;
            }
            continue;
        }
        if (f_keep_best <= f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            best        = it;
        }
    }

    if (best == states.end()) {
        return false;
    }
    best->t_last_used = ggml_time_us();
    return true;
}

// a model whose sequence state is one position rather than per-token rows: recurrent or hybrid. the same
// predicate the server uses to set n_swa_reuse to 0 (server-context.cpp), and the reason an entry of one can
// resume only at the tip its state was written at
static bool l2_state_is_recurrent(llama_context * ctx_tgt) {
    const llama_model * model = ctx_tgt ? llama_get_model(ctx_tgt) : nullptr;
    return model != nullptr && (llama_model_is_recurrent(model) || llama_model_is_hybrid(model));
}

server_prompt_cache::l2_choice server_prompt_cache::probe_choice(const server_tokens & tokens, const server_lora_id & lora, llama_context * ctx_tgt) const {
    // an empty seat, which is what a request that has not landed yet is: the same find_better a launch
    // ranks with, keep floor and all, so the probe cannot price a depth the launcher would refuse
    l2_choice out;
    server_prompt empty;
    int           lcp = 0;

    const auto it = find_better(empty, tokens, lora, lcp, &out);

    if (it != states.cend()) {
        // the one refusal load() adds on top of the ranking: a recurrent state written at an entry's tip
        // has no position for a request that stops short of it. Mirror it here, or a probe would promise
        // a restore that the loader then declines (see the refusal's own line in load_once)
        const bool tip_only = it->spilled() && it->prompt.checkpoints.empty() && it->spilled_checkpoints.empty()
                && tokens.size() <= (size_t) it->n_tokens_indexed()
                && l2_state_is_recurrent(ctx_tgt);

        out.would_restore = !tip_only && out.reuse > 0;
    }

    return out;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool * not_ready, uint64_t * fetch_key, size_t cells_avail, size_t n_seqs) {
    // a peer supersedes records while we run: the deeper one lands and the older file it replaces is unlinked
    // under it. A view of that file must not cost the whole prompt - drop it, re-list past the rate limit, and
    // let the record that superseded it, or the next best entry, answer. Own records keep the
    // discard-and-prefill behaviour
    load_arena_refused   = false;
    load_peer_down       = false;
    load_peer_failed     = false;
    load_ladder_relaunch = false;
    bool ladder_retried = false;
    // a claim of an install that ran across passes: its grant is as old as the install
    const bool resumed = fetch_key != nullptr && (*fetch_key & install_key_bit) != 0;
    for (int attempt = 0; attempt < 3; ++attempt) {
        bool peer_dead = false;

        load_ladder_retry = false;

        // only a retry is capped by the cells free right now: the entry the caller priced decides the first
        // attempt exactly as it did before
        const bool untouched = load_once(prompt, tokens_new, lora_new, ctx_tgt, ctx_dft, id_slot, not_ready, fetch_key, &peer_dead,
                                         attempt == 0 && !ladder_retried ? 0 : cells_avail, n_seqs);

        // [ladder] the install stopped at a group its peer answered no for, with no state to resume below it: the
        // seat's sequence is empty, and the restore is asked again from the top, cut before that group
        if (load_ladder_retry && !ladder_retried) {
            ladder_retried    = true;
            load_ladder_retry = false;
            prompt.clear();
            if (fetch_key != nullptr) {
                *fetch_key = 0;
            }
            if (not_ready != nullptr) {
                *not_ready = false;
            }
            n_ladder_retries++;
            SRV_DBG("%s", "__TEST_TAG_RESTORE_LADDER_RETRY__\n");
            // the retry is a new restore: the caller prices its room again rather than installing into cells
            // that were granted before the install began
            if (resumed) {
                load_ladder_relaunch = true;
                return false;
            }
            attempt--;
            continue;
        }

        if (!peer_dead) {
            // after a retry that restored nothing the seat's sequence is still the empty one the failed install
            // left, so the caller has to drop the seat's prompt with it
            if (ladder_retried && !loaded_state && !(not_ready != nullptr && *not_ready)) {
                return false;
            }
            return untouched;
        }

        refresh_peers(true);
    }

    return true;
}

bool server_prompt_cache::load_once(server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool * not_ready, uint64_t * fetch_key, bool * peer_dead, size_t cells_avail, size_t n_seqs) {
    int lcp_best = 0;

    loaded_groups.clear();
    loaded_state = false;
    loaded_from_peer = false;
    loaded_no_draft = false;

    // [restore-slice] this task's restore is already installed (or still installing) on the seat it was given: the
    // cache, the pool and the peer records were consulted when it started, and nothing here consults them again.
    // The caller skipped the seat search for it, and the seat's own state was saved before the install began
    if (fetch_key != nullptr && (*fetch_key & install_key_bit) != 0) {
        const int res = install_claim(*fetch_key, prompt, ctx_dft);

        if (res == 0) {
            // still filling: the seat is the install's, and the task waits on it another pass
            *not_ready = true;
            return true;
        }
        if (res == -2) {
            load_ladder_retry = true;
            return false;
        }

        // -1 = rolled back: the sequence holds nothing of this prompt, so the seat's prompt has to go with it
        return res > 0;
    }

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        // a retry can pick the deeper record that superseded the dead view; it installs only if the cells free
        // right now hold it by the room check's own formula (entry + 1 + one per sequence), else it is kept for
        // a turn that prices it and this one prefills
        if (cells_avail > 0 && (size_t) it_best->n_tokens_indexed() + 1 + n_seqs > cells_avail) {
            SRV_INF(" - L2: restore refused: the entry needs %zu cells and %zu are free - the entry is kept and the prompt is processed in full\n",
                    (size_t) it_best->n_tokens_indexed() + 1 + n_seqs, cells_avail);
            return true;
        }

        // a sequence state that lives in one position instead of in per-token rows resumes where it was written:
        // at the entry's tip, and a request that does not go past it has no position to resume at (an earlier
        // token would consume the tip twice). An entry whose file carries checkpoint states has a depth below the tip
        if (it_best->spilled() && it_best->prompt.checkpoints.empty() && it_best->spilled_checkpoints.empty()
                && tokens_new.size() <= (size_t) it_best->n_tokens_indexed()
                && l2_state_is_recurrent(ctx_tgt)) {
            SRV_INF(" - L2: restore refused: the entry holds a recurrent state at the end of %d tokens and the request is %zu, so there is no position below the tip to resume at - the entry is kept and the prompt is processed in full\n",
                    it_best->n_tokens_indexed(), tokens_new.size());

            return true; // nothing read and nothing taken: the entry stays for a request that goes past its tip
        }

        // [index-view] a view of a record holds no token list: its header is read back now that it is the entry
        // chosen. The seat takes the record's prompt for its own, and the decision below is made on the real
        // shared prefix - the index only ever gave a lower bound of it
        if (it_best->view_indexed() && it_best->prompt.tokens.empty()) {
            if (!materialize_view(*it_best)) {
                if (it_best->from_peer) {
                    load_peer_failed = true;
                    SRV_WRN(" - L2: %s could not be read back for its tokens - the view is dropped, this turn prefills\n",
                            it_best->spill_path.c_str());

                    if (peer_dead != nullptr) {
                        std::error_code ec_gone;
                        *peer_dead = !std::filesystem::exists(it_best->spill_path, ec_gone);
                    }

                    erase(it_best);
                } else {
                    // our own record: the file is not ours to lose on a header that would not read now. Gone, the
                    // entry goes with it; otherwise it is marked not a match and keeps what it names
                    SRV_WRN(" - L2: %s could not be read back for its tokens - this turn prefills\n",
                            it_best->spill_path.c_str());
                    std::error_code ec_gone;
                    if (!std::filesystem::exists(it_best->spill_path, ec_gone)) {
                        // as unspill_into() says it: a file that is not there cannot read back on any later attempt
                        SRV_WRN(" - L2: %s is gone: the entry is dead, not slow\n", it_best->spill_path.c_str());
                        erase(it_best);
                    } else {
                        it_best->broken = true;
                    }
                }
                return true; // a record this process cannot read is not a match
            }

            lcp_best = (int) it_best->prompt.tokens.get_common_prefix(tokens_new);

            // the same thresholds find_better() applied, on the exact prefix: a record whose blocks matched but whose
            // tokens do not share enough is left for a request that shares more
            const int   n_entry    = (int) it_best->prompt.tokens.size();
            const int   restorable = l2_restorable_depth(*it_best, lcp_best, state_recurrent);
            if (!l2_keep_candidate(n_entry, lcp_best, restorable, state_recurrent) || restorable < restore_min_tokens) {
                SRV_INF(" - L2: %s of %d tokens shares %d with this request: not a match, it stays for one that shares more\n",
                        it_best->spill_path.c_str(), n_entry, lcp_best);
                l2_settle_view(*it_best, has_mtmd);
                return true;
            }
        }

        // [l2-spill] the winning entry may have its bulk on disk.
        // [mover] for a whole-state record the read runs on the mover thread: a job that is not finished yet is
        // WAIT, and the caller hands the seat back and defers the task - the loop never waits on the disk. A
        // grouped record still reads here for now (its rows come from the pack store inside install_groups)
        std::shared_ptr<l2_fetch_job> staged;
        // a grouped entry's rows, read on another thread while this one reads the record's payload. Owned, because
        // a sliced install outlives this call and the stream is not movable
        auto rows_read = std::make_unique<cache_pack_store::stream>();
        // only an entry whose bytes are NOT in RAM: `spilled()` is "has a file", which is also true of a mirrored
        // entry - one that is in the tier and on disk. A RAM hit must stay the in-loop path it always was; sending
        // it through the mover would turn it into a disk read, a seat hand-back and a defer
        const bool hit_ram = it_best->resident;
        if (it_best->spilled() && !it_best->resident && it_best->groups.empty()) {
            staged = find_fetch(*it_best);
            if (staged == nullptr) {
                // [shard] where this request leaves the record, as the in-loop read below computes it
                const int rec_tokens = (int) it_best->prompt.tokens.size();
                const int want_depth = ladder_depth(*it_best, lcp_best < rec_tokens || (int) tokens_new.size() <= rec_tokens
                    ? std::min(lcp_best, (int) tokens_new.size() - 1)
                    : -1);
                staged = submit_fetch(*it_best, want_depth);
                if (staged != nullptr) {
                    SRV_INF(" - L2: reading %s off the loop (%zu tokens)\n",
                            it_best->spill_path.c_str(), tokens_new.size());
                    *not_ready = true;
                    if (fetch_key) {
                        *fetch_key = staged->key;
                    }
                    return true;
                }
                // no room in the staging - the cap is full, or this record is bigger than the whole cap. The read
                // happens here, as it did before the mover existed: slower for everyone, never a failure
                SRV_INF(" - L2: no staging room for %s (%.1f MiB against a %.1f MiB cap) - reading it on the loop\n",
                        it_best->spill_path.c_str(), it_best->spill_bytes / 1048576.0,
                        stage_bytes_cap / 1048576.0);
                staged = nullptr;
            } else if (!staged->done) {
                *not_ready = true;
                if (fetch_key) {
                    *fetch_key = staged->key;
                }
                return true;
            }

            if (staged != nullptr && !staged->ok) {
                if (it_best->from_peer) {
                    load_peer_failed = true;
                }
                drop_fetch(staged);
                if (staged->corrupt) {
                    SRV_WRN("%s", " - L2: the record is malformed - discarding it\n");
                    if (peer_dead != nullptr && it_best->from_peer) {
                        std::error_code ec_gone;
                        *peer_dead = !std::filesystem::exists(it_best->spill_path, ec_gone);
                    }
                    erase(it_best);
                } else if (staged->arena_full) {
                    load_arena_refused = true;   // the caller waits for room, bounded by the restore wait
                    SRV_WRN("%s", " - L2: no room in the state arena to read the record now - keeping it, the turn waits\n");
                } else if (staged->peer_down && restore_peer_wait_ms > 0) {
                    load_peer_down = true;   // [peer-wait] the caller waits for the peer, bounded by the restore wait
                    SRV_WRN("%s", " - L2: the record's peer does not answer - keeping it, the turn waits for the peer\n");
                } else {
                    // a transient failure (allocation, io, a cancel, a stop) keeps the record: this turn prefills
                    // and the next one tries the read again, instead of a bad afternoon deleting a conversation
                    SRV_WRN("%s", " - L2: could not read the record back this time - keeping it, this turn prefills\n");
                }
                return true; // nothing restored, but the slot is untouched
            }

            // the checkpoint states the record carries go into the entry now. A live read puts them there itself;
            // a staged one hands them over here, and without them a recurrent conversation cannot resume below
            // the tip and re-prefills the whole prompt
            if (staged != nullptr) {
                for (const auto & ck : staged->ckpts) {
                    const bool have = std::any_of(it_best->prompt.checkpoints.begin(), it_best->prompt.checkpoints.end(),
                            [&](const auto & c) { return c->n_tokens == ck->n_tokens; });
                    if (have) {
                        continue;
                    }
                    auto at = it_best->prompt.checkpoints.begin();
                    while (at != it_best->prompt.checkpoints.end() && (*at)->n_tokens < ck->n_tokens) {
                        ++at;
                    }
                    it_best->prompt.checkpoints.insert(at, ck);
                }

                // and the deepest of them is pinned here too: a staged read has no entry prompt while it runs, so
                // the pin cannot be taken in the read itself
                if (!it_best->prompt.checkpoints.empty()) {
                    const int64_t deepest = it_best->prompt.checkpoints.front()->n_tokens;
                    auto & pinned = it_best->prompt.pinned_n_tokens;
                    if (std::find(pinned.begin(), pinned.end(), deepest) == pinned.end()) {
                        pinned.push_back(deepest);
                        SRV_INF(" - L2: re-pinned the deepest restored state (n_tokens = %d)\n", (int) deepest);
                    }
                }
            }
        }

        if (!it_best->resident && !staged) {
            // [idle-progress] the rows and the payload of this restore are one read for the idle watchdog, and a read the
            // arena refuses gives back everything it counted
            const cache_read_attempt attempt;

            // the rows come off the packs while the payload comes off the record: two reads of different files into
            // different buffers, and the install still happens in the record's order once both are in
            // [row-prefetch] the rows read ahead while the task waited, or, with an arena, a read ahead into it now:
            // the install then finds a pass's worth of groups in memory instead of the ring's 64 MiB
            auto pf = take_row_prefetch(*it_best);
            if (!pf && restore_prefetch_bytes > 0 && prefetch_rows(*it_best)) {
                pf = take_row_prefetch(*it_best);
            }
            if (pf) {
                rows_read = std::move(pf);
            } else {
                begin_rows_read(*it_best, *rows_read);
            }

            // [shard] where this request leaves the record: a network read fetches the state the resume needs
            const int rec_tokens = (int) it_best->prompt.tokens.size();
            const int want_depth = ladder_depth(*it_best, lcp_best < rec_tokens || (int) tokens_new.size() <= rec_tokens
                ? std::min(lcp_best, (int) tokens_new.size() - 1)
                : -1);

            const auto read = unspill(*it_best, want_depth);

            if (read == L2_READ_CORRUPT) {
                if (it_best->from_peer) {
                    load_peer_failed = true;
                }
                SRV_WRN("%s", " - L2: the record is malformed - discarding it\n");
                if (peer_dead != nullptr && it_best->from_peer) {
                    std::error_code ec_gone;
                    *peer_dead = !std::filesystem::exists(it_best->spill_path, ec_gone);
                }
                erase(it_best);
                return true; // nothing restored
            }
            if (read == L2_READ_TRANSIENT) {
                // the read failed for a reason that may pass and the entry is a stub again: nothing is installed -
                // a partial payload here would be "restored" into the slot as if it were the conversation
                if (it_best->from_peer) {
                    load_peer_failed = true;
                }
                if (l2_arena_refused_tl) {
                    load_arena_refused = true;   // the caller waits for room, bounded by the restore wait
                    SRV_WRN("%s", " - L2: no room in the state arena to read the record now - keeping it, the turn waits\n");
                    // the stream's last groups are read on their own threads: stopped and waited for before the take-back
                    rows_read->cancel();
                    attempt.refused();
                } else if (l2_peer_down_tl && restore_peer_wait_ms > 0) {
                    load_peer_down = true;   // [peer-wait] the caller waits for the peer, bounded by the restore wait
                    SRV_WRN("%s", " - L2: the record's peer does not answer - keeping it, the turn waits for the peer\n");
                } else {
                    SRV_WRN("%s", " - L2: could not read the record back this time - keeping it, this turn prefills\n");
                }
                return true;
            }
        }

        // [draft-restore] the target installs below whatever the draft's fate, and a record that cannot bring the
        // draft says so instead of pretending: the draft's rows are only ever written by decoding the tokens they
        // stand for, so nothing rebuilds them below this seat's rows and every proposal over the hole is rejected
        // (production: 533 windows at 0.000 acceptance after one such restore). The seat turns drafting off for the
        // sequence rather than refuse the conversation - a prefill of 100-250k tokens is minutes of TTFT
        if (ctx_dft != nullptr) {
            const common_state_buf & drft      = staged != nullptr ? staged->drft      : it_best->data.drft;
            const common_state_buf & drft_tail = staged != nullptr ? staged->drft_tail : it_best->drft_tail;

            if (drft.empty() && drft_tail.empty() && it_best->draft_groups.empty()) {
                SRV_WRN(" - L2: the record of %d tokens carries no draft state - it installs without one, and drafting "
                        "is off for this sequence until it is prefilled again\n", (int) it_best->prompt.n_tokens());
                loaded_no_draft = true;
            }
        }

        const int64_t t_start = ggml_time_us();

        if (!it_best->groups.empty()) {
            // the rows are in the packs and the payload is what a span cannot carry. A group that is gone, or
            // that does not hash to what the record says, gives up the restore: the prompt is processed in full
            // and never half-restored
            if (install_slice_us > 0) {
                // [restore-slice] hand the install to the loop: the seat keeps the sequence it is filling, this task
                // waits on the job's key exactly as it waits on a record still being read, and every other seat
                // decodes between the slices. claim() installs the first slice here and answers whether it got any
                // further - a restore short enough to finish in one slice never leaves this call
                const uint64_t key = install_begin(it_best, ctx_tgt, ctx_dft, id_slot, lcp_best,
                                                   std::move(rows_read));

                if (key != 0) {
                    const int res = install_claim(key, prompt, ctx_dft);

                    if (res == 0) {
                        *not_ready = true;
                        if (fetch_key) {
                            *fetch_key = key;
                        }
                        return true;
                    }
                    if (res == -2) {
                        load_ladder_retry = true;
                        return false;
                    }

                    return res > 0;
                }
            }

            // TODO(l2-yield): blocking install, reads through the reserve ring; make it yield like install_begin().
            // Record: hands-off fleet/windows/2026-12-24/results-darwin-leti-gate.md, section "Second owner: L2 restore
            // read buffers"
            if (!install_groups(it_best, ctx_tgt, ctx_dft, id_slot, rows_read.get())) {
                // false, not true: the sequence was emptied before the first group was fetched, so the seat is
                // not "untouched" any more and its prompt has to go with the state - which is what a false
                // return makes the caller do, or the seat keeps a prompt whose rows are gone
                return false;
            }
        } else {
            // [mover] the bytes are in the fetch job's staging when there is one, the entry's buffers otherwise
            const common_state_buf & data = staged != nullptr ? staged->main : it_best->data.main;

            const size_t size = data.size();
            const int64_t t_inst = ggml_time_us();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, (const uint8_t *) data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
            // [mover] the install on its own, for the price of a staged restore: this is the part that stays on
            // the loop, and the number that says whether the staging is worth its buffers
            if (staged) {
                const double ms = (ggml_time_us() - t_inst) / 1000.0;
                SRV_INF(" - L2:   installed %.3f MiB from staging in %.1f ms (%.2f GiB/s)\n",
                        size / (1024.0 * 1024.0), ms, ms > 0.0 ? (size / 1073741824.0) / (ms / 1000.0) : 0.0);
            }
        }

        install_seat_cursor(it_best);

        // a grouped record names the draft's rows as groups of their own, and install_groups() has already put
        // them and the draft's non-row half into the draft context - as a PARTIAL, which is what they are. A
        // second install here would hand that partial to the whole-state reader, which refuses it and throws the
        // restored conversation away
        const bool draft_already_installed = !it_best->groups.empty() && !it_best->draft_groups.empty();

        if (!draft_already_installed) {
            // [mover] the draft's bytes came in the same staged read as the target's: a staged record whose draft
            // was read from `it_best->data.drft` would find it empty and then clear the seat's draft KV below,
            // losing MTP for every staged restore
            const auto & data = staged ? staged->drft : it_best->data.drft;

            // an entry written by a server that ran a draft context carries the draft's KV; a server without
            // one (a different --spec-type, or none) restores the target and drops the draft state - the
            // draft is an optimisation and its cache a copy of the target's, never the conversation. the
            // disk tier outlives the configuration that wrote it, so this happens
            // [mover] the bytes are a reference (the entry's buffer or a job's), so the decision is a flag: a draft
            // that cannot be installed is dropped, never handed to a null draft context
            const bool have_draft = !data.empty() && ctx_dft != nullptr;
            if (!data.empty() && ctx_dft == nullptr) {
                SRV_WRN("cached entry carries %zu bytes of draft state and this server has no draft context - dropping the draft state\n", data.size());
            }

            // the entry brings no draft state (an old record, or a ladder that shed it) while the seat's draft KV may
            // still hold the previous conversation, or a SHORTER snapshot of this one which nothing cuts: under the
            // restored target those cells sit at the wrong positions and every speculative batch fails
            // llama_batch_allocr's check (measured: target restored to 3511 tokens, draft at 3488, "inconsistent
            // sequence positions" on every step). drop them: an empty draft sequence skips the check, and the seat
            // drafts nothing at all for this sequence until a prefill fills it (loaded_no_draft, see prompt_load)
            if (!have_draft && ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
                SRV_INF(" - the entry carries no draft state: dropped the seat's draft KV for sequence %d\n", id_slot);
                loaded_no_draft = true;
            }

            if (have_draft) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    // the draft half of the record does not fit this draft context. The target is already in, and
                    // it is the conversation: drop the draft's KV, and draft nothing over the hole it leaves. The
                    // grouped path has done exactly this for as long as it has existed - a whole restore lost to
                    // the draft is the conversation gone for a cache the model can rebuild
                    SRV_WRN("the record's draft state (%zu bytes) did not install - keeping the restored target and dropping the draft\n", size);
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
                    loaded_no_draft = true;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        (hit_ram && !staged ? restores_ram : restores_disk)++;
        // [sched] a RAM-tier restore, installed between t_start and here; disk reads are counted where they are read
        if (sched_observer * o = sched_observer_get(); o != nullptr && o->stats_on && !staged && hit_ram) {
            const double ms = (ggml_time_us() - t_start) / 1000.0;
            const size_t b  = bytes_to_restore(*it_best);
            if (ms > 0.0 && b > 0) {
                o->stats.add(SS_RESTORE_GBPS,
                             sched_stats::tier_bucket(0, (int64_t) it_best->prompt.tokens.size()),
                             (b / 1e9) / (ms / 1000.0), ggml_time_ms());
            }
        }

        commit_lcp = lcp_best;
        install_commit_entry(it_best, prompt);
        commit_lcp = -1;

        // [mover] the staged bytes are installed: the job has done its work and its buffers can go. The file
        // stays, as it does after a live read
        if (staged) {
            if (staged->t_read_ms > 0.0) {
                SRV_INF(" - L2:   read off the loop in %.0f ms (%.2f GB/s), installed here\n",
                        staged->t_read_ms, (staged->main.size() / 1e9) / (staged->t_read_ms / 1000.0));
                if (sched_observer * o = sched_observer_get(); o != nullptr && o->stats_on) {
                    o->stats.add(SS_RESTORE_GBPS,
                                 sched_stats::tier_bucket(it_best->from_peer ? 2 : 1, (int64_t) it_best->prompt.tokens.size()),
                                 (staged->main.size() / 1e9) / (staged->t_read_ms / 1000.0), ggml_time_ms());
                }
            }
            drop_fetch(staged);
        }

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    poll_writes();

    // [media-embd] the images the entries in RAM name, published for the row store: an entry whose record is not on
    // the disk yet keeps its rows alive just the same, so a row never goes out from under a record that will name it
    {
        auto keys = std::make_shared<std::set<std::string>>();
        const auto add = [&](const server_tokens & toks) {
            for (const auto & [idx, ref] : toks.media_chunks()) {
                if (!ref.key_empty()) {
                    const std::string hex = server_embd_store_key_hex(ref.key);
                    if (!hex.empty()) {
                        keys->insert(hex);
                    }
                }
            }
        };
        for (const auto & state : states) {
            if (state.dropped || state.broken) {
                continue;
            }
            add(state.prompt.tokens);
            if (state.prompt.delta) {
                for (const auto & r : { state.prompt.delta->get(), state.prompt.delta->parent() }) {
                    if (r && r->media) {
                        add(*r->media);
                    }
                }
            }
        }
        server_embd_set_ram_live(std::move(keys));
    }

    // [l2-spill] move the oldest resident entry to disk rather than destroying it; spilled entries stay in `states`
    // (their token list is the index) but stop counting toward the RAM limit once their file lands. Measured as the
    // slabs the tier maps, with the entries waiting for the disk bounded as in alloc(). Unconditional: with the RAM
    // tier off (--cache-ram 0) it is what sends every entry straight to the disk when it leaves its seat
    make_room(0);

    trim_disk();

    // average size per token -- must count spilled bytes too, otherwise this
    // collapses once entries move to disk and limit_tokens stops binding
    size_t bytes_total = 0;
    for (const auto & state : states) {
        bytes_total += state.size_total();
    }

    const float size_per_token = std::max<float>(1.0f, float(bytes_total) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit. limit_size == 0 with the RAM tier on
    // is --cache-ram -1 (no limit), and treating that as "no budget to grow into" left the token limit at its base
    // value, which made -1 evict MORE aggressively than any large finite value. With the tier off nothing is
    // resident, so n_tokens_resident() is 0 and the limit cannot bind either way
    const size_t limit_tokens_cur = limit_size > 0
        ? std::max<size_t>(limit_tokens, limit_size/size_per_token)
        : std::numeric_limits<size_t>::max();

    // the token limit is the RAM tier's: it is derived from limit_size, the bytes the RESIDENT entries may
    // hold, and exists so a misjudged size_per_token cannot let them outgrow it. the disk tier has its own
    // budget in limit_disk, enforced by trim_disk(), so spilled entries are not counted here
    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens_resident() > limit_tokens_cur + pending_release_tokens()) {
            if (evict_batch_one()) {
                continue;
            }

            auto it = lru_find_inactive_first(states, active_seconds);

            if (it == states.end()) {
                break;
            }

            SRV_WRN(" - cache token limit (%zu, est: %zu) reached for the resident tier (%zu tokens), %s least-recently-used entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, n_tokens_resident(), disk_dir.empty() ? "removing" : "spilling", it->size_total() / (1024.0 * 1024.0));

            // an entry the RAM tier cannot keep goes to disk, as everywhere else in this cache; it is
            // destroyed only when it cannot be spilled
            if (spill(*it)) {
                continue;
            }

            erase(it);
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB RAM (%.3f MiB mapped, %.3f MiB waiting for the disk), %.3f MiB disk (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), size_mapped() / (1024.0 * 1024.0), pending_release_bytes() / (1024.0 * 1024.0),
            disk_size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB%s\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size_total() / (1024.0 * 1024.0), !state.resident ? " (spilled)" : state.spilled() ? " (mirrored)" : "");
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const server_lora_id & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused) {
            return {};
        }
    }

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // save whenever anything is lost: the slot's context past the common prefix is destroyed by
            // keep_first()/seq_rm(), and f_keep is the fraction PRESERVED. two unrelated conversations
            // sharing a 6.5k system prompt score f_keep > 0.9 while their distinguishing tail is thrown
            // away, so a 0.5 threshold never saved it. f_keep == 1.0 is a genuine continuation
            if (f_keep < 1.0f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);

    // the steps above log at SRV_TRC and a skip would otherwise emit nothing at all
    SLT_INF(*ret, "prompt cache %s: %zu entries, %.1f MiB RAM, %.1f MiB disk\n",
            update_cache ? "consulted" : "SKIPPED",
            prompt_cache->states.size(), prompt_cache->size() / 1048576.0, prompt_cache->disk_size() / 1048576.0);

    return { ret->id, update_cache };
}

const std::string & server_prompt_cache::l2_record_prefix(const std::string & name, const std::string & prefix) const {
    static const std::string none;

    if (name.rfind(prefix, 0) == 0) {
        return prefix;
    }

    if (alias_prefixes_.size() != model_key_aliases.size()) {
        alias_prefixes_.clear();
        for (const auto & a : model_key_aliases) {
            alias_prefixes_.push_back(std::string(L2_SPILL_PREFIX) + a + "-");
        }
    }

    for (const auto & a : alias_prefixes_) {
        if (name.rfind(a, 0) == 0) {
            return a;
        }
    }

    return none;
}

//
// [shard] forwarding: a conversation restored from another box's records is written by that box. The writer thread
// sends what this box would have appended and written; the owner appends what it lacks and lands the record
//

static constexpr uint32_t L2_FWD_MAGIC  = 0x31464A4C; // "LJF1"
static constexpr uint32_t L2_FWD_ROW    = 1;
static constexpr uint32_t L2_FWD_CKPT   = 2;
static constexpr uint32_t L2_FWD_RECORD = 3;

struct l2_fwd_frame_hdr {
    uint32_t type;
    uint32_t meta_len;
    uint64_t len;
};

struct l2_fwd_id {
    int32_t  pos_lo;
    int32_t  n_window;
    uint64_t hash_hi;
    uint64_t hash_lo;
};

namespace {
struct l2_fwd_body {
    std::vector<std::string>                     owned; // framing bytes, kept alive for the send
    std::vector<std::pair<const void *, size_t>> pieces;
    size_t                                       bytes = 0;

    void add(uint32_t type, const void * meta, uint32_t meta_len, const void * data, size_t n) {
        std::string h(sizeof(l2_fwd_frame_hdr) + meta_len, '\0');
        const l2_fwd_frame_hdr fh = { type, meta_len, (uint64_t) n };
        std::memcpy(h.data(), &fh, sizeof(fh));
        std::memcpy(h.data() + sizeof(fh), meta, meta_len);
        owned.push_back(std::move(h));
        pieces.emplace_back(owned.back().data(), owned.back().size());
        if (n > 0) {
            pieces.emplace_back(data, n);
        }
        bytes += n;
    }

    // one frame whose data is the record's pieces, in order
    void add_pieces(uint32_t type, const void * meta, uint32_t meta_len, const l2_record_pieces & rec) {
        add(type, meta, meta_len, nullptr, 0);
        const l2_fwd_frame_hdr fh = { type, meta_len, (uint64_t) rec.bytes };
        std::memcpy(owned.back().data(), &fh, sizeof(fh));
        rec.gather(pieces);
        bytes += rec.bytes;
    }

    template <typename B>
    void add_group(uint32_t type, const cache_group_id & id, const B & data) {
        const l2_fwd_id m = { id.key.pos_lo, id.key.n_window, id.hash_hi, id.hash_lo };
        add(type, &m, sizeof(m), data.data(), data.size());
    }
};
}

static bool l2_forward_send(const std::string & owner, l2_fwd_body & body, std::string & err) {
    static const uint32_t magic = L2_FWD_MAGIC;

    // owned strings must not move once pieces point into them
    std::vector<std::pair<const void *, size_t>> pieces;
    pieces.emplace_back(&magic, sizeof(magic));
    pieces.insert(pieces.end(), body.pieces.begin(), body.pieces.end());

    int         status = 0;
    std::string reply;

    if (!cache_vfs_post(cache_vfs_base(owner), "/cache/v1/ingest", pieces, status, reply, err)) {
        return false;
    }

    if (status != 200) {
        err = "the owner refused the record (" + std::to_string(status) + "): " + reply;
        return false;
    }

    return true;
}

// [shard] --cache-tier-peer-fallback: a seat whose forward failed for good is handed to the loop, which makes this box the
// conversation's owner and writes it here. A 409 is the owner asking for windows it lacks: the first is answered by a
// resend, the second in a row falls back
void server_prompt_cache::fwd_failed(const l2_write_job & job) {
    if (!job.forward.empty() && job.seq >= 0 &&
            std::find(fwd_refused_seqs.begin(), fwd_refused_seqs.end(), job.seq) == fwd_refused_seqs.end()) {
        fwd_refused_seqs.push_back(job.seq);
    }
    if (!peer_fallback || job.forward.empty() || job.seq < 0) {
        return;
    }

    const bool conflict = job.err.find("(409)") != std::string::npos;

    if (conflict && ++fwd_conflicts[job.seq] < 2) {
        return;
    }

    fwd_conflicts.erase(job.seq);

    if (std::find(fwd_fallback_seqs.begin(), fwd_fallback_seqs.end(), job.seq) == fwd_fallback_seqs.end()) {
        fwd_fallback_seqs.push_back(job.seq);
    }
}

// [shard] the dedup sets of the forward path are bounded in bytes and age. An entry expired or evicted from
// them is re-sent if its window or record comes again, which the owner treats as a no-op: a group the store
// holds is deduped, a record whose file is there answers "ok exists". 48 B per entry is the set node and
// allocator overhead on top of the value
static size_t l2_fwd_sent_cost(const cache_group_id & k) {
    return sizeof(cache_group_id) + k.key.model_key.capacity() + 48;
}

static size_t l2_fwd_record_cost(const std::string & k) {
    return sizeof(std::string) + k.size() + 48;
}

void server_prompt_cache::fwd_prune_locked() const {
    const int64_t now = ggml_time_us();
    while (!fwd_sent_fifo.empty() &&
           (now - fwd_sent_fifo.front().t_us > fwd_window_us || fwd_sent_bytes > fwd_bytes_cap)) {
        const fwd_sent_entry e = fwd_sent_fifo.front();
        fwd_sent_fifo.pop_front();
        fwd_sent.erase(e.id);
        fwd_sent_bytes -= std::min(fwd_sent_bytes, e.bytes);
    }
    while (!fwd_records_fifo.empty() &&
           (now - fwd_records_fifo.front().t_us > fwd_window_us || fwd_records_bytes > fwd_bytes_cap)) {
        const fwd_rec_entry e = fwd_records_fifo.front();
        fwd_records_fifo.pop_front();
        fwd_records.erase(e.key);
        fwd_records_bytes -= std::min(fwd_records_bytes, e.bytes);
    }
}

bool server_prompt_cache::fwd_sent_has_locked(const cache_group_id & k) const {
    fwd_prune_locked();
    return fwd_sent.count(k) != 0;
}

bool server_prompt_cache::fwd_record_has_locked(const std::string & key) const {
    fwd_prune_locked();
    return fwd_records.count(key) != 0;
}

void server_prompt_cache::fwd_sent_mark_locked(const cache_group_id & k) {
    if (fwd_sent.insert(k).second) {
        const size_t b = l2_fwd_sent_cost(k);
        fwd_sent_fifo.push_back({ k, ggml_time_us(), b });
        fwd_sent_bytes += b;
    }
    fwd_prune_locked();
}

void server_prompt_cache::fwd_record_mark_locked(const std::string & key) {
    if (fwd_records.insert(key).second) {
        const size_t b = l2_fwd_record_cost(key);
        fwd_records_fifo.push_back({ key, ggml_time_us(), b });
        fwd_records_bytes += b;
    }
    fwd_prune_locked();
}

void server_prompt_cache::fwd_clear_locked() {
    fwd_sent.clear();
    fwd_sent_fifo.clear();
    fwd_sent_bytes = 0;
    fwd_records.clear();
    fwd_records_fifo.clear();
    fwd_records_bytes = 0;
}

bool server_prompt_cache::fwd_has(cache_pack_store * owner_store, const cache_group_id & id) const {
    if (owner_store != nullptr && owner_store->exists(id)) {
        return true;
    }
    std::lock_guard<std::mutex> lk(fwd_mtx);
    cache_group_id k = id;
    k.key.model_key.clear();
    return fwd_sent_has_locked(k);
}

void server_prompt_cache::note_owner_now(const server_tokens & tokens, const std::string & was) {
    std::lock_guard<std::mutex> lk(owner_now_mtx);

    const int64_t now = ggml_time_us();
    const auto entry_cost = [](const owner_now_entry & e) {
        return sizeof(owner_now_entry) + e.was.size() + e.tokens.size() * sizeof(llama_token) + sizeof(server_tokens);
    };

    // an hour is long enough for the router to have read it off a reply; the bytes are capped with the count
    for (auto it = owner_now.begin(); it != owner_now.end();) {
        if (now - it->t_us > 3600ll * 1000 * 1000) {
            owner_now_bytes -= std::min(owner_now_bytes, entry_cost(*it));
            it = owner_now.erase(it);
        } else {
            ++it;
        }
    }
    const std::string was_key = cache_vfs_base(was).empty() ? was : cache_vfs_base(was);
    const size_t cost = sizeof(owner_now_entry) + was_key.size() +
                        tokens.size() * sizeof(llama_token) + sizeof(server_tokens);
    while (!owner_now.empty() && (owner_now.size() >= 64 || owner_now_bytes + cost > owner_now_cap_bytes)) {
        owner_now_bytes -= std::min(owner_now_bytes, entry_cost(owner_now.front()));
        owner_now.pop_front();
    }
    if (owner_now_bytes + cost > owner_now_cap_bytes) {
        return;   // one conversation's token list bigger than the whole bound: not remembered
    }

    owner_now.push_back(owner_now_entry{ tokens.clone(), was_key, now });
    owner_now_bytes += cost;
}

std::string server_prompt_cache::owner_now_for(const server_tokens & tokens, std::string & was) const {
    std::lock_guard<std::mutex> lk(owner_now_mtx);

    for (auto it = owner_now.rbegin(); it != owner_now.rend(); ++it) {
        const int n   = (int) it->tokens.size();
        const int lcp = (int) it->tokens.get_common_prefix(tokens);

        // the same conversation: it shares nearly all of what was taken over, not only a preamble
        if (n > 0 && lcp >= std::max(n / 2, n - 2048)) {
            was = it->was;
            return serve_url.empty() ? std::string("self") : serve_url;
        }
    }

    return std::string();
}

void server_prompt_cache::l2_forward_rows(l2_write_job & job) {
    if (job.new_groups.empty()) {
        return;
    }

    // [shard] --cache-tier-peer-forward-batch-mib: bodies of at most that much, so the owner holds one batch at a time
    size_t at = 0;

    while (at < job.new_groups.size()) {
        l2_fwd_body body;
        size_t      end = at;

        body.owned.reserve(job.new_groups.size());

        for (; end < job.new_groups.size(); ++end) {
            if (fwd_batch_bytes > 0 && end > at && body.bytes + job.new_groups[end].second.size() > fwd_batch_bytes) {
                break;
            }
            body.add_group(L2_FWD_ROW, job.new_groups[end].first, job.new_groups[end].second);
        }

        std::string err;

        if (!l2_forward_send(job.forward, body, err)) {
            job.status = -1;
            job.err    = err;
            // the owner may have punched what it took: the next pass asks its index again and resends
            std::lock_guard<std::mutex> lk(fwd_mtx);
            fwd_clear_locked();
            return;
        }

        wear_forwarded += body.bytes;
        {
            std::lock_guard<std::mutex> lk(fwd_mtx);
            for (size_t i = at; i < end; ++i) {
                cache_group_id k = job.new_groups[i].first;
                k.key.model_key.clear();
                fwd_sent_mark_locked(k);
            }
        }

        at = end;
    }

    job.new_groups.clear();
}

void l2_forward_record_pieces(server_prompt_cache::l2_write_job & job, bool zero_copy, l2_record_pieces & out);

// [stream] one forward body of parts: a frame's data read from the plan goes out as it is read, and its last piece
// only once the sequence is known not to have changed under the read, so the owner never takes a torn frame
static std::string l2_fwd_frame_head(uint32_t type, const void * meta, uint32_t meta_len, uint64_t n) {
    std::string h(sizeof(l2_fwd_frame_hdr) + meta_len, '\0');
    const l2_fwd_frame_hdr fh = { type, meta_len, n };
    std::memcpy(h.data(), &fh, sizeof(fh));
    std::memcpy(h.data() + sizeof(fh), meta, meta_len);
    return h;
}

static bool l2_fwd_post(const std::string & owner, const std::vector<cache_vfs_part> & parts, std::string & err) {
    int         status = 0;
    std::string reply;
    if (!cache_vfs_post_parts(cache_vfs_base(owner), "/cache/v1/ingest", parts, status, reply, err)) {
        return false;
    }
    if (status != 200) {
        err = "the owner refused the record (" + std::to_string(status) + "): " + reply;
        return false;
    }
    return true;
}

bool server_prompt_cache::l2_stream_forward_rows(l2_write_job & job) {
    static const uint32_t magic = L2_FWD_MAGIC;
    size_t at = 0;
    while (at < job.s_sends.size()) {
        std::vector<std::string>    heads;
        std::vector<cache_vfs_part> parts;
        size_t end = at, bytes = 0;
        for (; end < job.s_sends.size(); ++end) {
            if (fwd_batch_bytes > 0 && end > at && bytes + job.s_sends[end].n > fwd_batch_bytes) {
                break;
            }
            bytes += job.s_sends[end].n;
        }
        heads.reserve(end - at);
        parts.push_back({ &magic, sizeof(magic), nullptr });
        for (size_t i = at; i < end; ++i) {
            const auto &    snd = job.s_sends[i];
            const l2_fwd_id m   = { snd.id.key.pos_lo, snd.id.key.n_window, snd.id.hash_hi, snd.id.hash_lo };
            heads.push_back(l2_fwd_frame_head(L2_FWD_ROW, &m, sizeof(m), snd.n));
            parts.push_back({ heads.back().data(), heads.back().size(), nullptr });
            cache_vfs_part data;
            data.n       = snd.n;
            data.produce = [&job, &snd](const std::function<bool(const void *, size_t)> & put) {
                size_t got = 0;
                return l2_plan_put(job, snd.sec, [&](const void * p, size_t k) {
                    got += k;
                    return (got < snd.n || job.s_valid()) && put(p, k);
                });
            };
            parts.push_back(std::move(data));
        }
        std::string err;
        if (!l2_fwd_post(job.forward, parts, err)) {
            job.err = err;
            std::lock_guard<std::mutex> lk(fwd_mtx);
            fwd_clear_locked();
            return false;
        }
        wear_forwarded += bytes;
        {
            std::lock_guard<std::mutex> lk(fwd_mtx);
            for (size_t i = at; i < end; ++i) {
                cache_group_id k = job.s_sends[i].id;
                k.key.model_key.clear();
                fwd_sent_mark_locked(k);
            }
        }
        job.n_groups_new += end - at;
        at = end;
    }
    job.s_sends.clear();
    return true;
}

namespace {
// the record into a sink, all but its last bytes: those go only on commit(), once the read is known good
struct l2_holdback_buf : std::streambuf {
    explicit l2_holdback_buf(const std::function<bool(const void *, size_t)> & put) : put(put) {}
    bool commit() { return ok && (fill == 0 || put(buf, fill)) && ((fill = 0), true); }

protected:
    std::streamsize xsputn(const char * s, std::streamsize n) override {
        std::streamsize done = 0;
        while (done < n) {
            if (fill == sizeof(buf)) {
                ok   = ok && put(buf, fill);
                fill = 0;
                if (!ok) {
                    return done;
                }
            }
            const size_t k = std::min<size_t>(sizeof(buf) - fill, (size_t) (n - done));
            std::memcpy(buf + fill, s + done, k);
            fill += k;
            done += (std::streamsize) k;
        }
        return done;
    }
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        const char c = traits_type::to_char_type(ch);
        return xsputn(&c, 1) == 1 ? ch : traits_type::eof();
    }

private:
    const std::function<bool(const void *, size_t)> & put;
    char   buf[64 * 1024];
    size_t fill = 0;
    bool   ok   = true;
};
}

void server_prompt_cache::l2_stream_forward_record(l2_write_job & job) {
    static const uint32_t magic = L2_FWD_MAGIC;
    const std::string rname = std::filesystem::path(job.path).filename().string();
    {
        std::lock_guard<std::mutex> lk(fwd_mtx);
        if (fwd_record_has_locked(job.forward + "/" + rname)) {
            job.status = 1;
            job.new_ckpt_states.clear();
            return;
        }
        job.new_ckpt_states.erase(std::remove_if(job.new_ckpt_states.begin(), job.new_ckpt_states.end(), [&](const auto & cs) {
            cache_group_id k = cs.first;
            k.key.model_key.clear();
            return fwd_sent_has_locked(k);
        }), job.new_ckpt_states.end());
    }

    std::string err;
    size_t      sent_ahead = 0;
    std::vector<std::string>    heads;
    std::vector<cache_vfs_part> parts;
    heads.reserve(job.new_ckpt_states.size() + 1);
    parts.push_back({ &magic, sizeof(magic), nullptr });

    // the checkpoint states are shared buffers: ahead in bodies of their own under a batch cap, else with the record
    const auto add_state = [&](std::vector<std::string> & h, std::vector<cache_vfs_part> & pp, const auto & cs) {
        const l2_fwd_id m = { cs.first.key.pos_lo, cs.first.key.n_window, cs.first.hash_hi, cs.first.hash_lo };
        h.push_back(l2_fwd_frame_head(L2_FWD_CKPT, &m, sizeof(m), cs.second.size()));
        pp.push_back({ h.back().data(), h.back().size(), nullptr });
        pp.push_back({ cs.second.data(), cs.second.size(), nullptr });
    };
    if (fwd_batch_bytes > 0) {
        size_t at = 0;
        while (at < job.new_ckpt_states.size()) {
            std::vector<std::string>    sh;
            std::vector<cache_vfs_part> sp;
            size_t end = at, bytes = 0;
            sh.reserve(job.new_ckpt_states.size());
            sp.push_back({ &magic, sizeof(magic), nullptr });
            for (; end < job.new_ckpt_states.size(); ++end) {
                if (end > at && bytes + job.new_ckpt_states[end].second.size() > fwd_batch_bytes) {
                    break;
                }
                bytes += job.new_ckpt_states[end].second.size();
                add_state(sh, sp, job.new_ckpt_states[end]);
            }
            if (!l2_fwd_post(job.forward, sp, err)) {
                job.status = -1;
                job.err    = err;
                std::lock_guard<std::mutex> lk(fwd_mtx);
                fwd_clear_locked();
                return;
            }
            sent_ahead += bytes;
            at = end;
        }
    } else {
        for (const auto & cs : job.new_ckpt_states) {
            add_state(heads, parts, cs);
        }
    }

    // the record's length is known before its bytes: the framing of each section and the manifest are fixed sizes
    const size_t n_sec = 3 + (job.has_tail ? 1 : 0) + (job.bytes_drft_tail > 0 ? 1 : 0);
    const size_t rec_bytes = job.header.size() + n_sec * 2 * sizeof(uint64_t) + job.n_main() + job.n_drft() +
                             job.ckpt.size() + (job.has_tail ? job.n_tail() : 0) + (job.bytes_drft_tail > 0 ? job.n_drft_tail() : 0) +
                             (3 * sizeof(uint32_t) + n_sec * (sizeof(uint32_t) + 3 * sizeof(uint64_t)) + 2 * sizeof(uint64_t)) +
                             sizeof(uint64_t) + sizeof(L2_TRAILER_MAGIC);
    heads.push_back(l2_fwd_frame_head(L2_FWD_RECORD, rname.data(), (uint32_t) rname.size(), rec_bytes));
    parts.push_back({ heads.back().data(), heads.back().size(), nullptr });
    cache_vfs_part rec;
    rec.n       = rec_bytes;
    rec.produce = [&job](const std::function<bool(const void *, size_t)> & put) {
        l2_holdback_buf sb(put);
        std::ostream    f(&sb);
        f.write(job.header.data(), (std::streamsize) job.header.size());
        l2_write_record_body(f, job);
        return f.good() && job.s_valid() && sb.commit();
    };
    parts.push_back(std::move(rec));

    size_t body_bytes = 0;
    for (const auto & p : parts) {
        body_bytes += p.n;
    }
    if (!l2_fwd_post(job.forward, parts, err)) {
        job.status = -1;
        job.err    = err;
        std::lock_guard<std::mutex> lk(fwd_mtx);
        fwd_clear_locked();
        return;
    }
    wear_forwarded += body_bytes + sent_ahead;
    {
        std::lock_guard<std::mutex> lk(fwd_mtx);
        for (const auto & cs : job.new_ckpt_states) {
            cache_group_id k = cs.first;
            k.key.model_key.clear();
            fwd_sent_mark_locked(k);
        }
        fwd_record_mark_locked(job.forward + "/" + rname);
    }
    job.new_ckpt_states.clear();
    job.status = 1;
    SRV_INF(" - L2: [stream] forwarded %d tokens to their owner %s (%.3f MiB: record %.1f, checkpoint states %.1f)\n",
            job.n_tokens, job.forward.c_str(), (body_bytes + sent_ahead) / (1024.0 * 1024.0), rec_bytes / (1024.0 * 1024.0),
            (body_bytes + sent_ahead - rec_bytes) / (1024.0 * 1024.0));
}

void server_prompt_cache::l2_forward_record(l2_write_job & job) {
    if (job.plan) {
        l2_stream_forward_record(job);
        return;
    }
    const std::string rname = std::filesystem::path(job.path).filename().string();
    {
        // a record of the same tokens the owner already took: nothing new to send
        std::lock_guard<std::mutex> lk(fwd_mtx);
        if (fwd_record_has_locked(job.forward + "/" + rname)) {
            job.status = 1;
            job.new_ckpt_states.clear();
            return;
        }
    }

    {
        // states an earlier forward already took are named by this record, not sent again
        std::lock_guard<std::mutex> lk(fwd_mtx);
        job.new_ckpt_states.erase(std::remove_if(job.new_ckpt_states.begin(), job.new_ckpt_states.end(), [&](const auto & cs) {
            cache_group_id k = cs.first;
            k.key.model_key.clear();
            return fwd_sent_has_locked(k);
        }), job.new_ckpt_states.end());
    }

    l2_record_pieces rec;
    l2_forward_record_pieces(job, fwd_zero_copy, rec);

    const std::string name = std::filesystem::path(job.path).filename().string();

    l2_fwd_body body;
    body.owned.reserve(job.new_ckpt_states.size() + 1);

    std::string err;
    size_t      sent_ahead = 0;

    // [shard] --cache-tier-peer-forward-batch-mib: the states go ahead in bodies of their own and the record follows
    // alone. A state the owner took and a record it then refused is a state no record names, which it never punches
    if (fwd_batch_bytes > 0) {
        size_t at = 0;
        while (at < job.new_ckpt_states.size()) {
            l2_fwd_body sb;
            size_t      end = at;
            sb.owned.reserve(job.new_ckpt_states.size());
            for (; end < job.new_ckpt_states.size(); ++end) {
                if (end > at && sb.bytes + job.new_ckpt_states[end].second.size() > fwd_batch_bytes) {
                    break;
                }
                sb.add_group(L2_FWD_CKPT, job.new_ckpt_states[end].first, job.new_ckpt_states[end].second);
            }
            if (!l2_forward_send(job.forward, sb, err)) {
                job.status = -1;
                job.err    = err;
                std::lock_guard<std::mutex> lk(fwd_mtx);
                fwd_clear_locked();
                return;
            }
            sent_ahead += sb.bytes;
            at = end;
        }
    } else {
        for (const auto & cs : job.new_ckpt_states) {
            body.add_group(L2_FWD_CKPT, cs.first, cs.second);
        }
    }

    body.add_pieces(L2_FWD_RECORD, name.data(), (uint32_t) name.size(), rec);
    body.bytes += sent_ahead;

    if (!l2_forward_send(job.forward, body, err)) {
        job.status = -1;
        job.err    = err;
        // the owner may have punched what it took: the next pass asks its index again and resends
        std::lock_guard<std::mutex> lk(fwd_mtx);
        fwd_clear_locked();
        return;
    }

    wear_forwarded += body.bytes;
    {
        std::lock_guard<std::mutex> lk(fwd_mtx);
        for (const auto & cs : job.new_ckpt_states) {
            cache_group_id k = cs.first;
            k.key.model_key.clear();
            fwd_sent_mark_locked(k);
        }
        fwd_record_mark_locked(job.forward + "/" + rname);
    }
    job.new_ckpt_states.clear();
    job.status = 1;

    SRV_INF(" - L2: forwarded %d tokens to their owner %s (%.3f MiB: record %.1f, checkpoint states %.1f)\n",
            job.n_tokens, job.forward.c_str(), body.bytes / (1024.0 * 1024.0), rec.bytes / (1024.0 * 1024.0),
            (body.bytes - rec.bytes) / (1024.0 * 1024.0));
}

void l2_forward_record_pieces(server_prompt_cache::l2_write_job & job, bool zero_copy, l2_record_pieces & out) {
    out.clear();
    if (zero_copy) {
        // [mem-static] the framing is copied, the sections are the job's own buffers, alive until the send returns
        out.write(job.header.data(), (std::streamsize) job.header.size());
        l2_write_record_body(out, job);
        return;
    }
    std::ostringstream rec;
    rec.write(job.header.data(), (std::streamsize) job.header.size());
    l2_write_record_body(rec, job);
    const std::string bytes = rec.str();
    out.write(bytes.data(), (std::streamsize) bytes.size());
}

bool l2_stream_record_test(const std::string & header, const std::vector<char> & main, const std::vector<char> & tail,
                           const std::string & path_staged, const std::string & path_streamed,
                           const std::function<void()> & before, const std::function<void()> & after) {
    server_prompt_cache::l2_write_job job;
    job.version = L2_SPILL_VERSION_SECTIONS;
    job.header  = header;
    job.main.resize(main.size());
    std::memcpy(job.main.data(), main.data(), main.size());
    job.tail.resize(tail.size());
    std::memcpy(job.tail.data(), tail.data(), tail.size());
    job.has_tail = !tail.empty();

    std::string err;
    const auto body = [&](std::ostream & f) {
        f.write(job.header.data(), (std::streamsize) job.header.size());
        l2_write_record_body(f, job);
        return f.good();
    };
    if (!l2_write_durable(path_staged, true, err, body)) {
        return false;
    }

    // the producers hand the bytes over as the sequence reader does: through one bounce, a piece at a time
    uint8_t * bounce = cache_direct_buf_take();
    if (bounce == nullptr) {
        return false;
    }
    const auto from = [&](const std::vector<char> & v) {
        l2_stream_src src;
        src.n = v.size();
        src.produce = [&v, bounce](const l2_stream_put & put) {
            for (size_t at = 0; at < v.size(); at += CACHE_DIRECT_BUF_CAP) {
                const size_t k = std::min(CACHE_DIRECT_BUF_CAP, v.size() - at);
                std::memcpy(bounce, v.data() + at, k);
                if (!put(bounce, k)) {
                    return false;
                }
            }
            return true;
        };
        return src;
    };
    l2_stream_sources srcs;
    srcs.main = from(main);
    srcs.tail = from(tail);

    server_prompt_cache::l2_write_job sj;
    sj.version         = L2_SPILL_VERSION_SECTIONS;
    sj.header          = header;
    sj.has_tail        = !tail.empty();
    sj.streamed        = true;
    sj.src             = &srcs;
    const std::function<bool(std::ostream &)> sbody = [&](std::ostream & f) {
        f.write(sj.header.data(), (std::streamsize) sj.header.size());
        l2_write_record_body(f, sj);
        return f.good();
    };
    before();
    const bool ok = l2_write_durable(path_streamed, true, err, sbody);
    after();
    cache_direct_buf_give(bounce);
    return ok;
}

void l2_forward_record_test(const std::string & header, const std::vector<char> & main, const std::vector<char> & ckpt,
                            bool zero_copy, const std::function<void()> & before, const std::function<void()> & after,
                            std::string & sent, std::string & file) {
    server_prompt_cache::l2_write_job job;
    job.version = L2_SPILL_VERSION;
    job.header  = header;
    job.main.resize(main.size());
    std::memcpy(job.main.data(), main.data(), main.size());
    job.ckpt = ckpt;

    l2_record_pieces rec;
    rec.frame.reserve(4096);
    rec.list.reserve(64);
    before();
    l2_forward_record_pieces(job, zero_copy, rec);
    after();

    std::vector<std::pair<const void *, size_t>> pieces;
    rec.gather(pieces);
    sent.clear();
    for (const auto & [p, n] : pieces) {
        sent.append(static_cast<const char *>(p), n);
    }
    std::ostringstream f;
    f.write(job.header.data(), (std::streamsize) job.header.size());
    l2_write_record_body(f, job);
    file = f.str();
}

// the owner's side, on the --cache-tier-serve thread. The groups go to the stores (deduped), the record lands beside this
// box's own, and the loop indexes it as a record of its own at its next pass
int server_prompt_cache::ingest(const std::function<bool(const std::function<bool(const char *, size_t)> &)> & read,
                                std::string & reply) {
    // the body is never held whole: group frames are staged and written to the stores as the stage fills, and the
    // record frame is kept for the end. Both buffers belong to the process and serve one body at a time
    std::lock_guard<std::mutex> run(ingest_run_mtx);

    static constexpr size_t STAGE_MIN = 64ull << 20;
    static constexpr size_t FRAME_MAX = 4ull << 30;
    static constexpr size_t META_MAX  = 4096;

    // [ingest-shrink] both buffers take the size of the largest frame or record this server ever staged, and were
    // held for the process life: one forwarded record of 100+ MiB pinned that, and a box that took a single
    // forward kept a 64 MiB stage for good. They are this body's alone (one body at a time under ingest_run_mtx),
    // so they go back when it is done and the next body stages into fresh ones
    struct shrink_at_exit {
        server_prompt_cache * c;

        ~shrink_at_exit() {
            c->ingest_stage.reset();
            c->ingest_stage_cap = 0;
            c->ingest_rec.reset();
            c->ingest_rec_cap = 0;
        }
    } shrink_guard { this };

    if (ingest_stage_cap < STAGE_MIN) {
        ingest_stage.reset(new char[STAGE_MIN]);
        ingest_stage_cap = STAGE_MIN;
    }

    const auto id_of = [&](const std::string & meta, cache_group_id & id) {
        if (meta.size() != sizeof(l2_fwd_id)) {
            return false;
        }
        l2_fwd_id m;
        std::memcpy(&m, meta.data(), sizeof(m));
        id.key.model_key = model_key;
        id.key.pos_lo    = m.pos_lo;
        id.key.n_window  = m.n_window;
        id.hash_hi       = m.hash_hi;
        id.hash_lo       = m.hash_lo;
        return true;
    };

    struct staged {
        uint32_t       type;
        cache_group_id id;
        size_t         off;
        size_t         n;
    };

    std::vector<staged>         pending;
    std::vector<cache_group_id> frame_pins_rows;   // every group from its frame to the end, so no punch takes it
    std::vector<cache_group_id> frame_pins_ckpt;
    size_t                      used = 0;

    size_t written_rows = 0;
    size_t written_ckpt = 0;
    size_t n_new        = 0;

    int         fail_status = 0;
    std::string fail;

    const auto unpin_frames = [&]() {
        if (packs) {
            packs->unpin(frame_pins_rows);
        }
        if (packs_ckpt) {
            packs_ckpt->unpin(frame_pins_ckpt);
        }
    };

    const auto flush = [&]() -> bool {
        for (int pass = 0; pass < 2; ++pass) {
            const uint32_t     type  = pass == 0 ? L2_FWD_ROW : L2_FWD_CKPT;
            cache_pack_store * store = pass == 0 ? packs.get() : packs_ckpt.get();

            std::vector<cache_pack_store::group_write> batch;
            for (const auto & f : pending) {
                if (f.type == type) {
                    batch.push_back(cache_pack_store::group_write{ f.id, ingest_stage.get() + f.off, f.n });
                }
            }
            if (batch.empty()) {
                continue;
            }

            std::vector<char> deduped;
            std::vector<char> written;
            std::string       err;

            store->append_groups(batch, deduped, written, err);

            for (size_t i = 0; i < batch.size(); ++i) {
                if (!written[i]) {
                    fail_status = 507;
                    fail        = "a group did not land: " + err;
                    return false;
                }
                if (!deduped[i]) {
                    n_new++;
                    (pass == 0 ? written_rows : written_ckpt) += batch[i].n;
                }
            }
        }
        pending.clear();
        used = 0;
        return true;
    };

    enum { S_MAGIC, S_HDR, S_META, S_DATA } st = S_MAGIC;

    char             hbuf[sizeof(l2_fwd_frame_hdr)];
    size_t           hgot = 0;
    l2_fwd_frame_hdr fh   = {};
    std::string      meta;
    char *           dst  = nullptr;
    uint64_t         got  = 0;
    uint64_t         total = 0;

    bool        have_rec = false;
    std::string rec_name;
    size_t      rec_len  = 0;

    const auto begin_data = [&]() -> bool {
        dst = nullptr;
        got = 0;
        if (fh.type == L2_FWD_RECORD) {
            if (fh.len > ingest_rec_cap) {
                ingest_rec.reset(new char[fh.len]);
                ingest_rec_cap = fh.len;
            }
            have_rec = true;
            rec_name = meta;
            rec_len  = fh.len;
            dst      = ingest_rec.get();
        } else if (fh.type == L2_FWD_ROW || fh.type == L2_FWD_CKPT) {
            cache_pack_store * store = fh.type == L2_FWD_ROW ? packs.get() : packs_ckpt.get();
            cache_group_id     id;
            if (!id_of(meta, id) || store == nullptr) {
                fail_status = 400;
                fail        = "bad group frame";
                return false;
            }
            if (used + fh.len > ingest_stage_cap && !flush()) {
                return false;
            }
            if (fh.len > ingest_stage_cap) {
                ingest_stage.reset(new char[fh.len]);
                ingest_stage_cap = fh.len;
            }
            store->pin({ id });
            (fh.type == L2_FWD_ROW ? frame_pins_rows : frame_pins_ckpt).push_back(id);
            pending.push_back(staged{ fh.type, id, used, (size_t) fh.len });
            dst   = ingest_stage.get() + used;
            used += fh.len;
        }
        st = fh.len > 0 ? S_DATA : S_HDR;
        return true;
    };

    const bool ok = read([&](const char * data, size_t len) {
        total += len;
        while (len > 0) {
            if (st == S_MAGIC || st == S_HDR) {
                const size_t want = st == S_MAGIC ? sizeof(uint32_t) : sizeof(l2_fwd_frame_hdr);
                const size_t n    = std::min(want - hgot, len);
                std::memcpy(hbuf + hgot, data, n);
                hgot += n; data += n; len -= n;
                if (hgot < want) {
                    continue;
                }
                hgot = 0;
                if (st == S_MAGIC) {
                    uint32_t magic = 0;
                    std::memcpy(&magic, hbuf, sizeof(magic));
                    if (magic != L2_FWD_MAGIC) {
                        fail_status = 400;
                        fail        = "not a forwarded record";
                        return false;
                    }
                    st = S_HDR;
                    continue;
                }
                std::memcpy(&fh, hbuf, sizeof(fh));
                if (fh.len > FRAME_MAX || fh.meta_len > META_MAX) {
                    fail_status = 400;
                    fail        = "torn frame";
                    return false;
                }
                meta.clear();
                st = S_META;
                if (fh.meta_len == 0 && !begin_data()) {
                    return false;
                }
            } else if (st == S_META) {
                const size_t n = std::min<size_t>(fh.meta_len - meta.size(), len);
                meta.append(data, n);
                data += n; len -= n;
                if (meta.size() == fh.meta_len && !begin_data()) {
                    return false;
                }
            } else {
                const size_t n = (size_t) std::min<uint64_t>(fh.len - got, len);
                if (dst != nullptr) {
                    std::memcpy(dst + got, data, n);
                }
                got += n; data += n; len -= n;
                if (got == fh.len) {
                    st = S_HDR;
                }
            }
        }
        return true;
    });

    if (fail_status == 0 && (!ok || total < sizeof(uint32_t))) {
        fail_status = 400;
        fail        = "short body";
    }
    if (fail_status == 0 && (st != S_HDR || hgot != 0)) {
        fail_status = 400;
        fail        = "torn frame";
    }
    if (fail_status == 0) {
        flush();
    }
    if (fail_status != 0) {
        unpin_frames();
        reply = fail;
        return fail_status;
    }

    struct frame {
        uint32_t     type;
        std::string  meta;
        const char * data;
        size_t       len;
    };
    const frame rec_frame = { L2_FWD_RECORD, rec_name, ingest_rec.get(), rec_len };
    const frame * rec = have_rec ? &rec_frame : nullptr;

    // the record names its groups and states: they are held from here until the loop has given them to the entry,
    // so a punch between the append and the index cannot take what the record is about to name
    l2_spill_index_entry idx;

    std::vector<cache_group_id> pin_rows;
    std::vector<cache_group_id> pin_ckpt;
    std::string                 name;

    if (rec != nullptr) {
        name = rec->meta;

        // a peer that still writes under an alias key (another pool size, before the key named the window) forwards
        // records of the same geometry: they are taken as they are named
        bool keyed = name.rfind(std::string(L2_SPILL_PREFIX) + model_key + "-", 0) == 0;
        for (const auto & a : model_key_aliases) {
            keyed = keyed || name.rfind(std::string(L2_SPILL_PREFIX) + a + "-", 0) == 0;
        }

        if (!keyed || name.find('/') != std::string::npos || name.size() < 6 ||
            name.compare(name.size() - 6, 6, ".spill") != 0) {
            unpin_frames();
            reply = "not this model's record: " + name;
            return 409;
        }

        // read in place: the record is ingest_rec's bytes, and a string stream would copy it twice
        struct mem_buf : std::streambuf {
            mem_buf(const char * p, size_t n) {
                char * b = const_cast<char *>(p);
                setg(b, b, b + n);
            }
            pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode) override {
                char * at = dir == std::ios_base::beg ? eback() : dir == std::ios_base::cur ? gptr() : egptr();
                at += off;
                if (at < eback() || at > egptr()) {
                    return pos_type(off_type(-1));
                }
                setg(eback(), at, egptr());
                return pos_type(at - eback());
            }
            pos_type seekpos(pos_type pos, std::ios_base::openmode m) override {
                return seekoff(off_type(pos), std::ios_base::beg, m);
            }
        } hb(rec->data, rec->len);
        std::istream hs(&hb);
        uint32_t           version = 0;

        if (!l2_read_header(hs, name, has_mtmd, &idx, &version, nullptr) || idx.tokens.size() == 0) {
            unpin_frames();
            reply = "unreadable record header";
            return 400;
        }

        for (const auto & g : idx.groups) {
            if (g.hash_hi != 0 || g.hash_lo != 0) {
                pin_rows.push_back(g);
            }
        }
        for (const auto & g : idx.draft_groups) {
            if (g.hash_hi != 0 || g.hash_lo != 0) {
                pin_rows.push_back(g);
            }
        }
        for (const auto & g : idx.ckpt_named) {
            if (g.hash_hi != 0 || g.hash_lo != 0) {
                pin_ckpt.push_back(g);
            }
        }
    }

    if ((!pin_rows.empty() && !packs) || (!pin_ckpt.empty() && !packs_ckpt)) {
        unpin_frames();
        reply = "no store for the groups this record names";
        return 409;
    }

    if (packs) {
        packs->pin(pin_rows);
    }
    if (packs_ckpt) {
        packs_ckpt->pin(pin_ckpt);
    }

    const auto unpin_all = [&]() {
        if (packs) {
            packs->unpin(pin_rows);
        }
        if (packs_ckpt) {
            packs_ckpt->unpin(pin_ckpt);
        }
    };

    // the record's own pins hold its groups from here on
    unpin_frames();

    wear_add(L2_WEAR_ROWS,        L2_WEAR_INGEST, written_rows);
    wear_add(L2_WEAR_CHECKPOINTS, L2_WEAR_INGEST, written_ckpt);

    if (rec == nullptr) {
        reply = "ok rows " + std::to_string(n_new);
        return 200;
    }

    // every group and state the record names has to be here now, or the record would not install
    size_t missing = 0;

    for (const auto & g : pin_rows) {
        missing += packs->exists(g) ? 0 : 1;
    }
    for (const auto & g : pin_ckpt) {
        missing += packs_ckpt->exists(g) ? 0 : 1;
    }

    if (missing > 0) {
        unpin_all();
        reply = "missing " + std::to_string(missing) + " group(s) the record names";
        return 409;
    }

    // [dir-caps] the device the loop last found with the most room; without caps the first, as always
    const auto own_list = own_dirs();
    const size_t at_dir = dir_caps.empty() ? 0 : std::min(ingest_dir.load(), own_list.size() - 1);
    const std::string path = own_list[at_dir] + "/" + name;

    // a record is named by its tokens: one already here holds this conversation at this length, and writing it
    // again is wear for nothing
    {
        std::error_code ec;
        bool here = std::filesystem::exists(path, ec);
        for (size_t d = 0; !here && !dir_caps.empty() && d < own_list.size(); ++d) {
            here = std::filesystem::exists(own_list[d] + "/" + name, ec);
        }
        if (here) {
            unpin_all();
            reply = "ok exists rows " + std::to_string(written_rows) + " ckpt " + std::to_string(written_ckpt);
            return 200;
        }
    }

    // [pipeline-memory] the loop indexes a landed record at its next poll: a full queue answers "not now" so
    // the pins waiting for the loop cannot grow without bound
    {
        std::lock_guard<std::mutex> lk(ingest_mtx);
        if (ingest_done.size() + ingest_inflight >= ingest_done_max) {
            unpin_all();
            reply = "ingest backlog full";
            return 503;
        }
        ingest_inflight++;
    }

    {
        std::string werr;
        if (!l2_write_durable(path, disk_direct, werr, [&](std::ostream & f) {
                return (bool) f.write(rec->data, (std::streamsize) rec->len);
            })) {
            {
                std::lock_guard<std::mutex> lk(ingest_mtx);
                ingest_inflight--;
            }
            unpin_all();
            reply = "cannot write the record: " + werr;
            return 507;
        }
    }

    wear_add(L2_WEAR_MAIN, L2_WEAR_INGEST, rec->len);
    wear_records++;

    {
        std::lock_guard<std::mutex> lk(ingest_mtx);
        ingest_inflight--;
        ingest_done.push_back(ingested{ path, rec->len, std::move(pin_rows), std::move(pin_ckpt) });
    }

    if (write_wake) {
        write_wake();
    }

    reply = "ok new " + std::to_string(n_new) + " rows " + std::to_string(written_rows) + " ckpt " +
            std::to_string(written_ckpt) + " record " + std::to_string(rec->len);

    return 200;
}

// on the loop: a forwarded record is one of this box's own from now on. Its groups are referenced, the records it
// supersedes go, and the pins the ingest took are let go once the entry holds the groups itself
void server_prompt_cache::poll_ingest() {
    std::vector<ingested> done;
    {
        std::lock_guard<std::mutex> lk(ingest_mtx);
        done.swap(ingest_done);
    }

    for (auto & in : done) {
        const auto     fp = cache_vfs_istream(in.path);
        std::istream & f  = *fp;
        uint32_t       version = 0;

        l2_spill_index_entry idx;

        bool ok = f && l2_read_header(f, in.path, has_mtmd, &idx, &version, nullptr) && idx.tokens.size() > 0;

        if (ok && version >= L2_SPILL_VERSION_SECTIONS) {
            uint64_t record_bytes = 0;
            ok = l2_read_manifest(f, in.path, version, idx.sections, record_bytes);
            idx.has_tail   = ok && l2_find_section(idx.sections, L2_SECTION_TAIL) != nullptr;
            idx.draft_tail = ok && l2_find_section(idx.sections, L2_SECTION_DRFT_TAIL) != nullptr;
        }

        if (ok) {
            // the same record re-sent: the entry that names its path takes the new lists
            auto it = std::find_if(states.begin(), states.end(),
                    [&](const server_prompt_cache_state & st) { return st.spill_path == in.path && !st.from_peer; });

            if (it == states.end()) {
                states.emplace_back();
                it = std::prev(states.end());
            }

            auto & state = *it;

            state.ingested          = true;
            state.prompt.tokens     = std::move(idx.tokens);
            state.prompt.deep_reuse = idx.deep_reuse;
            state.prompt.delta      = idx.delta;
            state.prompt.lora       = idx.lora;
            state.prompt.checkpoints.clear();

            l2_set_spilled_ckpts(state, idx.checkpoints, idx.ckpt_state_bytes, idx.ckpt_named);

            if (packs_ckpt) {
                std::vector<cache_group_id> named;
                for (const auto & id : state.spilled_ckpt_named) {
                    if (id.hash_hi != 0 || id.hash_lo != 0) {
                        named.push_back(id);
                    }
                }
                set_entry_ckpt_groups(state, std::move(named));
            }

            state.spill_path        = in.path;
            state.spill_bytes       = in.bytes;
            state.spilled_tail      = idx.has_tail;
            state.spilled_drft_tail = idx.draft_tail;
            state.resident          = false;
            state.t_last_used       = ggml_time_us();
            state.broken            = set_entry_groups(state, idx.groups, idx.draft_groups) > 0;

            SRV_INF(" - L2: took a forwarded record of %d tokens as this box's own: %s\n", state.prompt.n_tokens(),
                    in.path.c_str());

            if (!state.broken) {
                release_superseded(state);
            }

            // [index-view] the record is the state now: the entry keeps the hashes and not the token list
            l2_state_view(state);
            trim_own_index();
            trim_index_entries();
        } else {
            SRV_WRN(" - L2: a forwarded record does not read back: %s\n", in.path.c_str());
        }

        if (packs) {
            packs->unpin(in.pin_rows);
        }
        if (packs_ckpt) {
            packs_ckpt->unpin(in.pin_ckpt);
        }
    }
}

bool server_prompt_cache::tip_allowed() {
    if (!tip_records) {
        return false;
    }

    const int64_t  now     = ggml_time_us();
    const uint64_t written = written_total();
    const uint64_t tokens  = tokens_processed.load();

    // one sample a second is enough to price a window of minutes
    if (tip_samples.empty() || now - tip_samples.back().first >= 1000 * 1000) {
        tip_samples.emplace_back(now, std::make_pair(written, tokens));
    }

    while (tip_samples.size() > 1 && now - tip_samples[1].first >= tip_window_us) {
        tip_samples.pop_front();
    }

    const uint64_t w_win = written - tip_samples.front().second.first;
    const uint64_t t_win = tokens  - tip_samples.front().second.second;

    bool ok = true;
    if (tip_budget_bytes > 0 && w_win >= tip_budget_bytes) {
        ok = false;
    }
    if (ok && tip_mib_per_token > 0.0 && (double) w_win / (1024.0 * 1024.0) > tip_mib_per_token * (double) std::max<uint64_t>(t_win, 1)) {
        ok = false;
    }

    if (ok) {
        tip_granted++;
    } else {
        if (tip_refused == 0 || tip_granted > 0) {
            SRV_INF(" - L2: tip record refused: %.1f MiB written over %zu tokens in the last %lld s (budget %.1f MiB, %.3f MiB/token)\n",
                    w_win / (1024.0 * 1024.0), (size_t) t_win, (long long) (tip_window_us / 1000000),
                    tip_budget_bytes / (1024.0 * 1024.0), tip_mib_per_token);
        }
        tip_refused++;
        tip_granted = 0;
    }

    return ok;
}

// [shard] the owner's side of a takeover, on the serving thread: the record is dropped on the loop's next pass
int server_prompt_cache::release(const std::string & name, std::string & reply) {
    if (name.rfind(L2_SPILL_PREFIX, 0) != 0 || name.find('/') != std::string::npos) {
        reply = "not a record name";
        return 400;
    }

    {
        std::lock_guard<std::mutex> lk(release_mtx);
        release_pending.push_back(name);
    }

    if (write_wake) {
        write_wake();
    }

    reply = "ok";
    return 200;
}

// a prompt that is a released record's conversation: another box writes it now. Expires after an hour, and when a
// request brings the conversation back here (refresh_peers_for() lifts it)
bool server_prompt_cache::is_released(const server_prompt & prompt) const {
    for (const auto & r : released) {
        if (prompt.tokens.size() >= r.second.size() && prompt.tokens.get_common_prefix(r.second) >= r.second.size()) {
            return true;
        }
    }
    return false;
}

void server_prompt_cache::poll_release() {
    std::vector<std::string> names;
    {
        std::lock_guard<std::mutex> lk(release_mtx);
        names.swap(release_pending);
    }

    const int64_t now = ggml_time_us();
    released.erase(std::remove_if(released.begin(), released.end(),
            [&](const auto & r) { return now - r.first > 3600ll * 1000 * 1000; }), released.end());

    for (const auto & name : names) {
        for (auto it = states.begin(); it != states.end(); ++it) {
            if (it->from_peer || !it->spilled() || std::filesystem::path(it->spill_path).filename().string() != name) {
                continue;
            }
            SRV_INF(" - L2: released %d tokens to their new owner: %s\n", it->n_tokens_indexed(), name.c_str());
            // [index-view] the prefix the release holds is the record's token list: read back when the index
            // holds a view of it
            if (it->view_indexed() && it->prompt.tokens.empty()) {
                if (!materialize_view(*it)) {
                    SRV_WRN(" - L2: %s could not be read back for its tokens: the release is not recognized later\n",
                            it->spill_path.c_str());
                }
            }
            released.emplace_back(now, it->prompt.tokens.clone());
            // [delta] the state and its record go on the release: the ids they named would go with them, so their
            // stubs are written here for the new owner and every peer to resolve the next delta on
            if (it->prompt.delta) {
                const auto own = own_dirs();
                const std::string dir = own.empty() ? std::string() : own.front();
                const std::string sess = it->sessions.size() == 1 && it->sessions[0] != "*" ? it->sessions[0] : "";
                std::vector<server_delta_record_ptr> cand;
                const auto add = [&](const server_delta_record_ptr & r) {
                    if (r && std::none_of(cand.begin(), cand.end(), [&](const auto & c) { return c->id == r->id; })) {
                        cand.push_back(r);
                    }
                };
                add(it->prompt.delta->get());
                add(it->prompt.delta->parent());
                add(it->prompt.delta->prev());
                for (const auto & r : cand) {
                    // [delta-lazy] a record indexed from a cache file carries no window: a stub written from it would
                    // resolve to nothing, so its window is read back first
                    if (r->window_lazy && !hydrate_delta(it->spill_path, r)) {
                        continue;
                    }
                    const auto rec = server_delta_resolve(r, it->prompt.tokens);
                    if (rec && !rec->window_lazy && rec->tokens && !dir.empty()) {
                        server_delta_stub_write(dir, model_key, *rec, sess);
                    }
                }
            }
            erase(it);
            break;
        }
    }

    // [released-cap] the list is a token prefix per released conversation for up to an hour: bounded in bytes so a
    // box that releases many conversations does not hold their token lists for the hour, oldest out first. One
    // whose prefix was dropped is simply not recognized as released here, and this box writes it again if it
    // comes back
    static const size_t released_cap = [] {
        if (const char * e = std::getenv("LLAMA_CACHE_RELEASED_BYTES")) {
            return (size_t) std::strtoull(e, nullptr, 10);
        }
        return (size_t) 8 << 20;
    }();

    size_t released_bytes = 0;
    for (const auto & r : released) {
        released_bytes += r.second.size() * sizeof(llama_token);
    }
    while (released.size() > 1 && released_bytes > released_cap) {
        released_bytes -= released.front().second.size() * sizeof(llama_token);
        released.erase(released.begin());
    }
}

// [session-release] the writer's side work: what the server thread must not wait on. Called between jobs only
void server_prompt_cache::side_drain() {
    std::vector<std::string> unlinks;
    std::vector<std::string> lines;
    std::string rewrite;
    bool rewrite_set = false;
    bool punch = false;
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        unlinks.swap(side_unlink);
        lines.swap(side_log);
        side_log_pending_bytes = 0;
        rewrite.swap(side_log_rewrite);
        rewrite_set        = side_log_rewrite_set;
        side_log_rewrite_set = false;
        punch      = side_punch;
        side_punch = false;
    }

    for (const auto & path : unlinks) {
        if (!unlink_own(path, "released with its session")) {
            std::error_code ec;
            if (std::filesystem::exists(path, ec)) {
                SRV_WRN(" - L2: the record of a released session could not be removed: %s\n", path.c_str());
            }
        }
    }
    if (!unlinks.empty()) {
        // [media-embd] a record that went takes the rows it named with it, unless another record still names them
        server_embd_drop_unreferenced();
    }

    // [pipeline-memory] past its cap the log is rewritten from the live entries, written whole and renamed
    if (rewrite_set) {
        const std::string path = sessions_log_path();
        std::string err;
        if (!path.empty() && !l2_write_durable(path, /*direct*/ false, err, [&](std::ostream & f) {
                return (bool) f.write(rewrite.data(), (std::streamsize) rewrite.size());
            })) {
            SRV_WRN(" - L2: could not rewrite %s: %s\n", path.c_str(), err.c_str());
        }
    }

    if (!lines.empty()) {
        const std::string path = sessions_log_path();
        std::ofstream f(path, std::ios::app | std::ios::binary);
        for (const auto & line : lines) {
            f.write(line.data(), (std::streamsize) line.size());
        }
        f.flush();
        if (!f) {
            SRV_WRN(" - L2: could not append to %s: the sessions of %zu change(s) are not on disk\n", path.c_str(),
                    lines.size());
        }
    }

    if (punch) {
        for (auto * store : { packs.get(), packs_ckpt.get() }) {
            if (store == nullptr) {
                continue;
            }
            std::string err;
            const size_t got = store->reclaim(err);
            if (!err.empty()) {
                SRV_WRN(" - L2: reclaiming after a session release: %s\n", err.c_str());
            }
            if (got > 0) {
                SRV_INF(" - L2: punched %.3f MiB a released session's records named (%s)\n", got / (1024.0 * 1024.0),
                        store->summary().c_str());
            }
        }
    }
}

void server_prompt_cache::side_kick() {
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        if (!side_pending()) {
            return;
        }
        if (!l2_thread.joinable()) {
            l2_thread = std::thread([this] { l2_worker(); });
        }
    }
    l2_cv.notify_all();
}

std::string server_prompt_cache::sessions_log_path() const {
    return disk_dir.empty() ? std::string() : disk_dir + "/sessions-" + model_key + ".log";
}

// an id goes into the log as one field: a name the format cannot carry is no session at all
static bool l2_session_loggable(const std::string & id) {
    if (id.empty() || id.size() > 256) {
        return false;
    }
    for (unsigned char c : id) {
        if (c <= 0x20 || c == 0x7f) {
            return false;
        }
    }
    return true;
}

void server_prompt_cache::log_sessions(const server_prompt_cache_state & state, char op, const std::vector<std::string> & ids) {
    if (disk_dir.empty() || !state.spilled() || state.from_peer) {
        return;
    }

    const std::string name = std::filesystem::path(state.spill_path).filename().string();
    std::vector<std::string> lines;

    if (op == '0') {
        lines.push_back(std::string("0\t") + name + "\n");
    } else {
        for (const auto & id : ids) {
            if (l2_session_loggable(id)) {
                lines.push_back(std::string(1, op) + "\t" + name + "\t" + id + "\n");
            }
        }
    }

    if (lines.empty()) {
        return;
    }

    size_t add_bytes = 0;
    for (const auto & l : lines) {
        add_bytes += l.size();
    }
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        if (side_log_pending_bytes + add_bytes > side_log_max_bytes) {
            side_log_dropped += lines.size();
            sessions_log_rewrite_due = true;
        } else {
            side_log.insert(side_log.end(), lines.begin(), lines.end());
            side_log_pending_bytes += add_bytes;
            sessions_log_queued   += add_bytes;
        }
        if (sessions_log_bytes + sessions_log_queued > sessions_log_cap_bytes) {
            sessions_log_rewrite_due = true;
        }
    }
    side_kick();
}

// [pipeline-memory] drop the oldest ids of one entry until its list fits the per-entry cap
void server_prompt_cache::entry_sessions_trim(server_prompt_cache_state & state, bool log) {
    size_t bytes = server_sessions_bytes(state.sessions);
    if (bytes <= sessions_entry_cap_bytes) {
        return;
    }
    std::vector<std::string> dropped;
    size_t k = 0;
    while (k < state.sessions.size() && bytes > sessions_entry_cap_bytes) {
        bytes -= sizeof(std::string) + state.sessions[k].size();
        dropped.push_back(state.sessions[k]);
        k++;
    }
    state.sessions.erase(state.sessions.begin(), state.sessions.begin() + (std::ptrdiff_t) k);
    if (log && !dropped.empty()) {
        log_sessions(state, '-', dropped);
    }
}

// [pipeline-memory] and across entries: the least recently used entries give ids up first
void server_prompt_cache::sessions_trim_global(bool log) {
    size_t total = 0;
    for (const auto & st : states) {
        total += server_sessions_bytes(st.sessions);
    }
    if (total <= sessions_cap_bytes) {
        return;
    }
    std::vector<server_prompt_cache_state *> order;
    order.reserve(states.size());
    for (auto & st : states) {
        if (!st.from_peer) {
            order.push_back(&st);
        }
    }
    std::sort(order.begin(), order.end(), [](const server_prompt_cache_state * a, const server_prompt_cache_state * b) {
        return a->t_last_used < b->t_last_used;
    });
    for (auto * st : order) {
        while (total > sessions_cap_bytes && !st->sessions.empty()) {
            const std::string id = st->sessions.front();
            total -= sizeof(std::string) + id.size();
            st->sessions.erase(st->sessions.begin());
            if (log && st->spilled() && !st->from_peer) {
                log_sessions(*st, '-', { id });
            }
        }
        if (total <= sessions_cap_bytes) {
            break;
        }
    }
}

// [pipeline-memory] the log past its cap is rewritten from the live entries on the server thread; the writer
// thread does the file work
void server_prompt_cache::compact_sessions_log_if_due() {
    if (!sessions_log_rewrite_due) {
        return;
    }
    const std::string path = sessions_log_path();
    sessions_log_rewrite_due = false;
    if (path.empty()) {
        return;
    }
    std::string body;
    for (const auto & st : states) {
        if (st.from_peer || !st.spilled()) {
            continue;
        }
        const std::string name = std::filesystem::path(st.spill_path).filename().string();
        for (const auto & id : st.sessions) {
            if (l2_session_loggable(id)) {
                body += "+\t" + name + "\t" + id + "\n";
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(l2_mtx);
        side_log_rewrite     = std::move(body);
        side_log_rewrite_set = true;
        side_log.clear();
        side_log_pending_bytes = 0;
        sessions_log_bytes   = side_log_rewrite.size();
        sessions_log_queued  = 0;
    }
    side_kick();
}

void server_prompt_cache::entry_add_session(server_prompt_cache_state & state, const std::string & id) {
    if (id.empty() || std::find(state.sessions.begin(), state.sessions.end(), id) != state.sessions.end()) {
        return;
    }
    state.sessions.push_back(id);
    entry_sessions_trim(state);
    if (std::find(state.sessions.begin(), state.sessions.end(), id) != state.sessions.end()) {
        log_sessions(state, '+', { id });
    }
    sessions_trim_global();
}

void server_prompt_cache::entry_add_sessions(server_prompt_cache_state & state, const std::vector<std::string> & add) {
    std::vector<std::string> added;
    for (const auto & id : add) {
        if (!id.empty() && std::find(state.sessions.begin(), state.sessions.end(), id) == state.sessions.end()) {
            state.sessions.push_back(id);
            added.push_back(id);
        }
    }
    if (!added.empty()) {
        entry_sessions_trim(state);
        std::vector<std::string> kept;
        for (const auto & id : added) {
            if (std::find(state.sessions.begin(), state.sessions.end(), id) != state.sessions.end()) {
                kept.push_back(id);
            }
        }
        if (!kept.empty()) {
            log_sessions(state, '+', kept);
        }
        sessions_trim_global();
    }
}

// replayed in order, then written back as one "+" line per session of a record that is still here: a crash between
// a record and its line leaves the record untagged, which keeps it
void server_prompt_cache::load_sessions_log() {
    const std::string path = sessions_log_path();
    if (path.empty()) {
        return;
    }

    std::map<std::string, std::vector<std::string>> by_name;
    {
        std::ifstream f(path);
        // [dir-caps] disk_dir moved off a read-only directory: the log it had is read from there and compacted here
        if (!f && !meta_legacy_dir.empty()) {
            f.open(meta_legacy_dir + "/sessions-" + model_key + ".log");
        }
        for (std::string line; std::getline(f, line);) {
            if (line.size() < 3 || line[1] != '\t') {
                continue;
            }
            const char        op   = line[0];
            const size_t      tab  = line.find('\t', 2);
            const std::string name = line.substr(2, tab == std::string::npos ? std::string::npos : tab - 2);
            const std::string id   = tab == std::string::npos ? std::string() : line.substr(tab + 1);
            auto & ids = by_name[name];
            if (op == '0') {
                ids.clear();
            } else if (op == '+' && !id.empty()) {
                server_sessions_union(ids, { id });
            } else if (op == '-') {
                ids.erase(std::remove(ids.begin(), ids.end(), id), ids.end());
            }
        }
    }

    std::string body;
    int n = 0;
    for (auto & st : states) {
        if (st.from_peer || !st.spilled()) {
            continue;
        }
        const std::string name = std::filesystem::path(st.spill_path).filename().string();
        auto it = by_name.find(name);
        if (it == by_name.end() || it->second.empty()) {
            continue;
        }
        server_sessions_union(st.sessions, it->second);
        entry_sessions_trim(st, false);
        n++;
    }
    sessions_trim_global(false);
    for (const auto & st : states) {
        if (st.from_peer || !st.spilled()) {
            continue;
        }
        const std::string name = std::filesystem::path(st.spill_path).filename().string();
        auto it = by_name.find(name);
        if (it == by_name.end() || it->second.empty()) {
            continue;
        }
        for (const auto & id : st.sessions) {
            if (l2_session_loggable(id)) {
                body += "+\t" + name + "\t" + id + "\n";
            }
        }
    }

    if (by_name.empty() && body.empty()) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        sessions_log_bytes = ec ? 0 : (size_t) sz;
        return;
    }

    std::string err;
    if (!l2_write_durable(path, /*direct*/ false, err, [&](std::ostream & f) {
            return (bool) f.write(body.data(), (std::streamsize) body.size());
        })) {
        SRV_WRN(" - L2: could not compact %s: %s\n", path.c_str(), err.c_str());
    }
    sessions_log_bytes = body.size();

    SRV_INF(" - L2: %d record(s) name their sessions, from %s\n", n, path.c_str());
}

bool server_prompt_cache::session_busy(const std::string & id) const {
    for (const auto & st : states) {
        if (!st.from_peer && (st.writing || st.loading) &&
                std::find(st.sessions.begin(), st.sessions.end(), id) != st.sessions.end()) {
            return true;
        }
    }
    return false;
}

server_prompt_cache::session_release_result server_prompt_cache::release_session(const std::string & id, bool keep_preamble) {
    session_release_result res;

    if (id.empty() || id == "*") {
        return res;
    }

    auto reclaimable = [&]() {
        return (packs ? packs->bytes_reclaimable() : 0) + (packs_ckpt ? packs_ckpt->bytes_reclaimable() : 0);
    };

    const size_t reclaimable_before = reclaimable();
    bool unref = false;

    for (auto it = states.begin(); it != states.end();) {
        auto & st = *it;
        auto   f  = std::find(st.sessions.begin(), st.sessions.end(), id);

        if (st.from_peer || st.dropped || f == st.sessions.end() || (st.preamble && keep_preamble)) {
            ++it;
            continue;
        }

        if (st.writing || st.loading) {
            // a write lands or a read ends first; the caller comes back for it
            res.busy = true;
            ++it;
            continue;
        }

        st.sessions.erase(f);

        if (!st.sessions.empty()) {
            // another session holds this conversation too: it stays, without this one
            if (st.preamble) {
                SRV_INF(" - L2: session %s released; the preamble entry of %d tokens stays for %zu other reader(s)%s\n",
                        id.c_str(), st.prompt.n_tokens(), st.sessions.size(),
                        std::find(st.sessions.begin(), st.sessions.end(), "*") != st.sessions.end() ? ", one unnamed" : "");
            }
            log_sessions(st, '-', { id });
            ++it;
            continue;
        }

        // a record is named by its tokens: another entry naming the file, or writing the same tokens to it now,
        // keeps it
        bool shared = false;
        const int st_n = st.n_tokens_indexed();
        if (st.spilled()) {
            for (const auto & other : states) {
                if (&other == &st) {
                    continue;
                }
                if (other.spill_path == st.spill_path ||
                        (other.writing && !other.spilled() && (int) other.prompt.tokens.size() == st_n &&
                         entry_lcp(st, other.prompt.tokens) == st_n)) {
                    shared = true;
                    break;
                }
            }
        }

        if (st.resident) {
            res.ram_entries++;
        }
        res.bytes += st.size();
        if (st.spilled() && !shared) {
            res.disk_records++;
            res.bytes += st.spill_bytes;
            log_sessions(st, '0', {});
        }
        unref = unref || !st.groups.empty() || !st.draft_groups.empty() || !st.ckpt_groups.empty() ||
                !st.ckpt_trail.empty() || !st.wt_trail.empty();

        SRV_INF(" - L2: session %s released: %d tokens%s%s\n", id.c_str(), st_n,
                st.resident ? ", RAM" : "", st.spilled() && !shared ? ", record" : "");

        it = erase(it, /*defer_unlink*/ true);
    }

    if (unref) {
        const size_t reclaimable_after = reclaimable();
        res.bytes += reclaimable_after > reclaimable_before ? reclaimable_after - reclaimable_before : 0;
        {
            std::lock_guard<std::mutex> lk(l2_mtx);
            side_punch = true;
        }
        side_kick();
    }

    return res;
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;

                // the split would be inside a media chunk
                if (task.tokens[n_cur] == LLAMA_TOKEN_NULL) {
                    n_cur = 0;
                }
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}

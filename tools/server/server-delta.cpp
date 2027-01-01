#include "server-delta.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <random>
#include <unordered_set>
#include <vector>

#include "hash/hash.h"
#include "hash/xxhash/xxhash.h"
#include "cache-vfs.h"
#include "log.h"
#include "server-embd.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <string_view>

static int64_t delta_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

size_t server_delta_record::bytes() const {
    size_t n = sizeof(*this) + id.size() + body_hash.size() + params_key.size() + seam.size();
    if (tokens) {
        // [token-share] a shared list is counted by every record that names it: the figure is what a record holds
        // when it holds one alone, and the [mem] sum is an upper bound on the bytes the records really cost
        n += tokens->size() * sizeof(llama_token);
    }
    // the windows are a few messages; their text is what costs
    std::function<size_t(const json &)> text = [&](const json & v) -> size_t {
        if (v.is_string()) {
            return v.get<std::string>().size();
        }
        size_t s = 16;
        if (v.is_array() || v.is_object()) {
            for (const auto & e : v) {
                s += text(e);
            }
        }
        return s;
    };
    n += text(window) + text(history);
    return n;
}

void server_delta_link::set_record(server_delta_record_ptr r) {
    std::lock_guard<std::mutex> lock(mtx);
    rec = std::move(r);
}

void server_delta_link::set_final() {
    std::lock_guard<std::mutex> lock(mtx);
    final = true;
}

server_delta_record_ptr server_delta_link::get() const {
    std::lock_guard<std::mutex> lock(mtx);
    return final ? rec : nullptr;
}

void server_delta_link::set_parent(server_delta_record_ptr r) {
    std::lock_guard<std::mutex> lock(mtx);
    par = std::move(r);
}

server_delta_record_ptr server_delta_link::parent() const {
    std::lock_guard<std::mutex> lock(mtx);
    return final ? par : nullptr;
}

bool server_delta_link::has_parent() const {
    std::lock_guard<std::mutex> lock(mtx);
    return par != nullptr;
}

server_delta_record_ptr server_delta_link::prev() const {
    std::lock_guard<std::mutex> lock(mtx);
    return par;
}


namespace {
struct delta_writer {
    std::string out;
    template <typename T> void put(const T & v) { out.append(reinterpret_cast<const char *>(&v), sizeof(T)); }
    void put_str(const std::string & v) {
        put((uint64_t) v.size());
        out.append(v);
    }
    void put_tokens(const llama_token * p, size_t n) {
        put((uint64_t) n);
        out.append(reinterpret_cast<const char *>(p), n * sizeof(llama_token));
    }
};

struct delta_reader {
    const char * p;
    const char * end;
    template <typename T> bool get(T & v) {
        if ((size_t) (end - p) < sizeof(T)) {
            return false;
        }
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return true;
    }
    bool get_str(std::string & v) {
        uint64_t n = 0;
        if (!get(n) || (uint64_t) (end - p) < n) {
            return false;
        }
        v.assign(p, (size_t) n);
        p += n;
        return true;
    }
    // [delta-lazy] a string this reader does not need: its bytes are stepped over, nothing allocated
    bool skip_str() {
        uint64_t n = 0;
        if (!get(n) || (uint64_t) (end - p) < n) {
            return false;
        }
        p += n;
        return true;
    }
    bool get_tokens(llama_tokens & v) {
        uint64_t n = 0;
        if (!get(n) || (uint64_t) (end - p) / sizeof(llama_token) < n) {
            return false;
        }
        v.resize((size_t) n);
        memcpy(v.data(), p, (size_t) n * sizeof(llama_token));
        p += n * sizeof(llama_token);
        return true;
    }
};

constexpr uint32_t DELTA_REC_VERSION = 3;
}

// the record's prompt as the server tokenizes it: with its media chunks when it has any
static server_tokens delta_prompt_of(const server_delta_record & rec, bool has_mtmd) {
    // [token-share] over the record's own list, not a copy of it
    return rec.media ? rec.media->clone() : server_tokens(rec.tokens, has_mtmd);
}

// one record's blob: what the state past `lcp` adds to the shared head, which may carry media markers as NULL
static std::string delta_write_record_blob(const server_delta_record & rec, int32_t lcp,
                                           const server_tokens::prompt_hash & hash, bool media_flag,
                                           const llama_token * extra, uint64_t n_extra) {
    delta_writer w;
    w.put(DELTA_REC_VERSION);
    w.put_str(rec.id);
    w.put_str(rec.body_hash);
    w.put_str(rec.params_key);
    w.put(lcp);
    w.put(hash);
    w.put((uint8_t) (media_flag ? 1 : 0));
    w.put(n_extra);
    for (uint64_t i = 0; i < n_extra; i++) {
        w.put((llama_token) extra[i]);
    }
    w.put(rec.n_stable);
    w.put_str(rec.seam);
    w.put(rec.seam_mark);
    w.put(rec.n_seam);
    w.put((uint8_t) (rec.single ? 1 : 0));
    w.put((uint64_t) rec.cuts.size());
    for (const auto & c : rec.cuts) {
        w.put(c.first);
        w.put(c.second);
    }
    w.put_str(rec.window.dump());
    w.put((uint64_t) rec.n_keep);
    w.put((uint64_t) rec.n_drop);
    w.put((uint64_t) rec.n_hist);
    w.put((uint64_t) rec.spans.spans.size());
    for (const auto & sp : rec.spans.spans) {
        w.put((int32_t) sp.role);
        w.put((uint64_t) sp.pos);
        w.put((uint64_t) sp.len);
    }
    w.put(rec.spans.preamble_end);
    w.put((uint64_t) rec.spans.lead_ends.size());
    for (const int32_t e : rec.spans.lead_ends) {
        w.put(e);
    }
    return w.out;
}

std::string server_delta_serialize(const server_delta_record & rec, const server_tokens & record_tokens) {
    if (!rec.tokens || rec.id.empty() || rec.window_lazy) {
        // [delta-lazy] a window that was never read back would be written empty: no record is better than a wrong one
        return std::string();
    }
    server_tokens prompt;
    server_tokens::prompt_hash hash = {};
    size_t lcp = 0;
    try {
        prompt = delta_prompt_of(rec, record_tokens.has_mtmd);
        lcp = prompt.get_common_prefix(record_tokens);
        if (lcp < std::min(prompt.size(), record_tokens.size())) {
            // the state continues the record's conversation but re-tokenizes its seam differently (the generation
            // prompt's last token met the reply's first one here and not in the record). Past the record's stable
            // history prefix its own tokens are the extra the reader puts back after the shared one
            if (rec.media != nullptr || rec.n_stable < 0 || lcp < (size_t) rec.n_stable || lcp == 0) {
                return std::string();
            }
        }
        // the text past the record; media there has no chunk in the record to name
        for (size_t i = lcp; i < prompt.size(); i++) {
            if (prompt[i] == LLAMA_TOKEN_NULL) {
                return std::string();
            }
        }
        server_tokens head = record_tokens.clone();
        head.keep_first(lcp);
        hash = head.get_hash();
    } catch (const std::exception &) {
        return std::string();
    }
    std::vector<llama_token> extra(prompt.size() - lcp);
    for (size_t i = 0; i < extra.size(); i++) {
        extra[i] = prompt[lcp + i];
    }
    return delta_write_record_blob(rec, (int32_t) lcp, hash, rec.media != nullptr,
                                   extra.empty() ? nullptr : extra.data(), (uint64_t) extra.size());
}

static server_delta_record_ptr delta_deserialize_impl(const char * data, size_t n, size_t * used) {
    const char * const begin = data;
    delta_reader r { data, data + n };
    auto rec = std::make_shared<server_delta_record>();
    uint32_t version = 0;
    uint8_t  single  = 0;
    uint8_t  media   = 0;
    uint64_t n_cuts = 0, n_keep = 0, n_drop = 0, n_hist = 0, n_spans = 0, n_lead = 0;
    std::string window;
    if (!r.get(version) || version != DELTA_REC_VERSION || !r.get_str(rec->id) || !r.get_str(rec->body_hash) ||
        !r.get_str(rec->params_key) || !r.get(rec->n_tokens_rec) || rec->n_tokens_rec < 0 || !r.get(rec->hash_rec) || !r.get(media) || !r.get_tokens(rec->extra) ||
        !r.get(rec->n_stable) || !r.get_str(rec->seam) || !r.get(rec->seam_mark) || !r.get(rec->n_seam) ||
        !r.get(single) || !r.get(n_cuts) || n_cuts > (uint64_t) (r.end - r.p) / 8) {
        return nullptr;
    }
    rec->single    = single != 0;
    rec->media_rec = media != 0;
    for (uint64_t i = 0; i < n_cuts; i++) {
        std::pair<int32_t, int32_t> c;
        if (!r.get(c.first) || !r.get(c.second)) {
            return nullptr;
        }
        rec->cuts.push_back(c);
    }
    if (!r.get_str(window) || !r.get(n_keep) || !r.get(n_drop) || !r.get(n_hist) || !r.get(n_spans) ||
        n_spans > (uint64_t) (r.end - r.p) / 20) {
        return nullptr;
    }
    rec->window = json::parse_no_throw(window);
    if (rec->window.is_discarded() || !rec->window.is_array()) {
        return nullptr;
    }
    rec->n_keep = (size_t) n_keep;
    rec->n_drop = (size_t) n_drop;
    rec->n_hist = (size_t) n_hist;
    for (uint64_t i = 0; i < n_spans; i++) {
        int32_t  role = 0;
        uint64_t pos = 0, len = 0;
        if (!r.get(role) || !r.get(pos) || !r.get(len)) {
            return nullptr;
        }
        rec->spans.add((common_chat_role) role, (size_t) pos, (size_t) len);
    }
    if (!r.get(rec->spans.preamble_end) || !r.get(n_lead) || n_lead > 2) {
        return nullptr;
    }
    for (uint64_t i = 0; i < n_lead; i++) {
        int32_t e = 0;
        if (!r.get(e)) {
            return nullptr;
        }
        rec->spans.lead_ends.push_back(e);
    }
    rec->t_made_ms = rec->t_used_ms = delta_now_ms();
    if (used != nullptr) {
        *used = (size_t) (r.p - begin);
    }
    return rec;
}

server_delta_record_ptr server_delta_deserialize(const char * data, size_t n) {
    return delta_deserialize_impl(data, n, nullptr);
}

// [delta-lazy] the same record without what only a use needs: what a lookup compares (the id, the record's token
// count and hash, the extra tokens) and its id fields. The seam and the window stay in the file; the index of four
// thousand records then holds ids and lookups, not a text and two JSON message arrays per record
server_delta_record_ptr server_delta_deserialize_lazy(const char * data, size_t n) {
    delta_reader r { data, data + n };
    auto rec = std::make_shared<server_delta_record>();
    uint32_t version = 0;
    uint8_t  single  = 0;
    uint8_t  media   = 0;
    uint64_t n_cuts = 0, n_keep = 0, n_drop = 0, n_hist = 0, n_spans = 0, n_lead = 0;
    if (!r.get(version) || version != DELTA_REC_VERSION || !r.get_str(rec->id) || !r.get_str(rec->body_hash) ||
        !r.get_str(rec->params_key) || !r.get(rec->n_tokens_rec) || rec->n_tokens_rec < 0 || !r.get(rec->hash_rec) || !r.get(media) || !r.get_tokens(rec->extra) ||
        !r.get(rec->n_stable) || !r.skip_str() || !r.get(rec->seam_mark) || !r.get(rec->n_seam) ||
        !r.get(single) || !r.get(n_cuts) || n_cuts > (uint64_t) (r.end - r.p) / 8) {
        return nullptr;
    }
    rec->single    = single != 0;
    rec->media_rec = media != 0;
    for (uint64_t i = 0; i < n_cuts; i++) {
        std::pair<int32_t, int32_t> c;
        if (!r.get(c.first) || !r.get(c.second)) {
            return nullptr;
        }
        rec->cuts.push_back(c);
    }
    if (!r.skip_str() || !r.get(n_keep) || !r.get(n_drop) || !r.get(n_hist) || !r.get(n_spans) ||
        n_spans > (uint64_t) (r.end - r.p) / 20) {
        return nullptr;
    }
    rec->window_lazy = true;
    rec->n_keep = (size_t) n_keep;
    rec->n_drop = (size_t) n_drop;
    rec->n_hist = (size_t) n_hist;
    for (uint64_t i = 0; i < n_spans; i++) {
        int32_t  role = 0;
        uint64_t pos = 0, len = 0;
        if (!r.get(role) || !r.get(pos) || !r.get(len)) {
            return nullptr;
        }
        rec->spans.add((common_chat_role) role, (size_t) pos, (size_t) len);
    }
    if (!r.get(rec->spans.preamble_end) || !r.get(n_lead) || n_lead > 2) {
        return nullptr;
    }
    for (uint64_t i = 0; i < n_lead; i++) {
        int32_t e = 0;
        if (!r.get(e)) {
            return nullptr;
        }
        rec->spans.lead_ends.push_back(e);
    }
    rec->t_made_ms = rec->t_used_ms = delta_now_ms();
    return rec;
}

static const char DELTA_STUB_MAGIC[4] = { 'D', 'L', 'S', '1' };
static const uint32_t DELTA_STUB_MEDIA_MAGIC = 0x314D4C44u; // "DLM1"

server_delta_stub server_delta_stub_encode(const server_delta_record & rec, const std::string & session) {
    server_delta_stub out;
    if (!rec.tokens || session.size() > 255) {
        return out;
    }
    // the window and the render params repeat across a conversation's turns: they go to a side file named by hash
    server_delta_record bare = rec;
    bare.window     = json::array();
    bare.params_key = "";
    bare.history    = json();
    std::string tail;
    if (rec.media) {
        // a record with media past its first chunk has no shared head: the stub carries the whole prompt, markers
        // included, and the chunk metadata beside it. The chunks' data does not travel; a delta use restores it
        // from the media store or from a state tier that still holds the prefix
        std::vector<std::pair<uint64_t, std::string>> chunks;
        const server_tokens & prompt = *rec.media;
        for (size_t i = 0; i < prompt.size();) {
            if (prompt[i] != LLAMA_TOKEN_NULL) {
                i++;
                continue;
            }
            const auto * ref = prompt.find_chunk_at(i);
            const mtmd_input_chunk * ch = ref != nullptr ? ref->get() : nullptr;
            if (ch == nullptr) {
                return out;
            }
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(ch);
            if (n_tok == 0 || i + n_tok > prompt.size()) {
                return out;
            }
            size_t len = 0;
            if (mtmd_input_chunk_save(ch, nullptr, 0, &len) != 0 || len == 0) {
                return out;
            }
            std::string chunk_blob(len, '\0');
            if (mtmd_input_chunk_save(ch, chunk_blob.data(), len, &len) != 0) {
                return out;
            }
            chunks.emplace_back(i, std::move(chunk_blob));
            i += n_tok;
        }
        delta_writer w;
        w.put(DELTA_STUB_MEDIA_MAGIC);
        w.put((uint32_t) chunks.size());
        for (const auto & c : chunks) {
            w.put((uint64_t) c.first);
            w.put((uint64_t) c.second.size());
            w.out.append(c.second);
        }
        tail = std::move(w.out);
    }
    // against no record: every token is in the stub's own extra
    std::vector<llama_token> prompt_tokens(rec.tokens->size());
    for (size_t i = 0; i < prompt_tokens.size(); i++) {
        prompt_tokens[i] = (*rec.tokens)[i];
    }
    const server_tokens empty_head;
    const std::string blob = delta_write_record_blob(bare, 0, empty_head.get_hash(), false,
                                                     prompt_tokens.empty() ? nullptr : prompt_tokens.data(),
                                                     (uint64_t) prompt_tokens.size());
    if (blob.empty()) {
        return out;
    }
    out.window      = json{ { "w", rec.window }, { "p", rec.params_key } }.dump();
    out.window_hash = hash_sha256_hex(out.window.data(), out.window.size()).substr(0, 32);
    out.bytes.append(DELTA_STUB_MAGIC, 4);
    out.bytes.append(out.window_hash);
    out.bytes.push_back((char) (uint8_t) session.size());
    out.bytes.append(session);
    out.bytes.append(blob);
    out.bytes.append(tail);
    return out;
}

bool server_delta_stub_id_ok(const std::string & id) {
    return !id.empty() && id.size() <= 128 &&
           id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos;
}

static uint64_t delta_stub_cap_bytes() {
    static const uint64_t v = [] {
        const char * e = getenv("LLAMA_DELTA_STUB_MIB");
        return (uint64_t) (e != nullptr ? std::max(0LL, atoll(e)) : 1024LL) << 20;
    }();
    return v;
}

static bool delta_stub_put(const std::string & path, const std::string & bytes) {
    const std::string tmp = path + ".w";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f || !f.write(bytes.data(), (std::streamsize) bytes.size())) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

// the oldest stubs and windows go first once they hold more than the cap; a window is touched whenever a stub names
// it, so it outlives the stubs that need it
static void delta_stub_trim(const std::string & dir, const std::string & key) {
    struct f { std::filesystem::file_time_type t; uint64_t n; std::filesystem::path p; };
    std::vector<f> all;
    uint64_t total = 0;
    std::error_code ec;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string fn = e.path().filename().string();
        if (fn.rfind("dls-" + key + "-", 0) != 0 && fn.rfind("dlw-" + key + "-", 0) != 0) {
            continue;
        }
        std::error_code ec2;
        const uint64_t n = e.file_size(ec2);
        const auto     t = e.last_write_time(ec2);
        if (!ec2) {
            all.push_back({ t, n, e.path() });
            total += n;
        }
    }
    if (total <= delta_stub_cap_bytes()) {
        return;
    }
    std::sort(all.begin(), all.end(), [](const f & a, const f & b) { return a.t < b.t; });
    size_t removed = 0;
    for (const auto & x : all) {
        if (total <= delta_stub_cap_bytes() / 10 * 8) {
            break;
        }
        std::error_code ec2;
        if (std::filesystem::remove(x.p, ec2)) {
            total -= x.n;
            removed++;
        }
    }
    LOG_INF("srv  %12.*s: [delta-stub] trimmed %zu files, %.1f MiB left\n", 12, __func__, removed,
            total / 1048576.0);
    if (removed > 0) {
        server_embd_drop_unreferenced();
    }
}

bool server_delta_stub_write(const std::string & dir, const std::string & key, const server_delta_record & rec,
                             const std::string & session) {
    static std::atomic<uint64_t> n_written{0}, bytes_written{0};
    if (dir.empty() || !rec.tokens || !server_delta_stub_id_ok(rec.id)) {
        return false;
    }
    const server_delta_stub stub = server_delta_stub_encode(rec, session);
    if (stub.bytes.empty()) {
        return false;
    }
    const int64_t t0 = ggml_time_us();
    const std::string wpath = dir + "/dlw-" + key + "-" + stub.window_hash + ".json";
    size_t wnew = 0;
    std::error_code ec;
    if (std::filesystem::exists(wpath, ec)) {
        std::filesystem::last_write_time(wpath, std::filesystem::file_time_type::clock::now(), ec);
    } else if (delta_stub_put(wpath, stub.window)) {
        wnew = stub.window.size();
    } else {
        LOG_WRN("srv  %12.*s: [delta-stub] %s: the window could not be written to %s\n", 12, __func__,
                rec.id.c_str(), dir.c_str());
        return false;
    }
    if (!delta_stub_put(dir + "/dls-" + key + "-" + rec.id + ".bin", stub.bytes)) {
        LOG_WRN("srv  %12.*s: [delta-stub] %s: the stub could not be written to %s\n", 12, __func__,
                rec.id.c_str(), dir.c_str());
        return false;
    }
    const uint64_t n   = ++n_written;
    const uint64_t tot = bytes_written += stub.bytes.size() + wnew;
    LOG_INF("srv  %12.*s: [delta-stub] %s: %zu tokens, %zu bytes, window %zu bytes%s, %.1f ms; %llu stubs, %.1f MiB written\n",
            12, __func__, rec.id.c_str(), rec.tokens->size(), stub.bytes.size(), stub.window.size(), wnew ? " (new)" : "",
            (ggml_time_us() - t0) / 1000.0, (unsigned long long) n, tot / 1048576.0);
    if (n % 64 == 1) {
        delta_stub_trim(dir, key);
    }
    return true;
}

// [media-embd] the chunk keys a stub names: the rows its record needs are not evicted while the stub is there, so a
// record never outlives an image of its own
bool server_delta_stub_row_keys(const std::string & bytes, std::vector<std::string> & keys) {
    if (server_delta_stub_window_hash(bytes).empty()) {
        return false;
    }
    const size_t at = 37 + (uint8_t) bytes[36];
    size_t used = 0;
    auto rec = delta_deserialize_impl(bytes.data() + at, bytes.size() - at, &used);
    if (!rec || rec->n_tokens_rec != 0) {
        return false;
    }
    const size_t rest = at + used;
    if (rest + 8 > bytes.size() || memcmp(bytes.data() + rest, &DELTA_STUB_MEDIA_MAGIC, 4) != 0) {
        return true; // a text-only record names no image
    }
    delta_reader r { bytes.data() + rest + 4, bytes.data() + bytes.size() };
    uint32_t n_chunks = 0;
    if (!r.get(n_chunks)) {
        return false;
    }
    std::string prev_id;
    uint32_t    part = 0;
    for (uint32_t i = 0; i < n_chunks; i++) {
        uint64_t start = 0, len = 0;
        if (!r.get(start) || !r.get(len) || (uint64_t) (r.end - r.p) < len) {
            return false;
        }
        const char * const blob = r.p;
        mtmd_input_chunk * ch = mtmd_input_chunk_load(r.p, (size_t) len);
        r.p += len;
        if (ch == nullptr) {
            return false;
        }
        // a run of chunks sharing one id are slices of one file, as the tokenizer counts them
        const char * id_c = mtmd_input_chunk_get_id(ch);
        const std::string id = id_c != nullptr ? id_c : "";
        part = !id.empty() && id == prev_id ? part + 1 : 0;
        prev_id = id;
        mtmd_input_chunk_free(ch);
        // the key the store names the chunk by is the hash of its saved metadata and its part, which is the blob the
        // stub carries: hashing the bytes as they are keeps it the key the tower's rows were stored under
        if (server_media_enabled()) {
            std::string buf(blob, (size_t) len);
            buf.append((const char *) &part, sizeof(part));
            const std::string hex = server_embd_store_key_hex(hash_sha256(buf.data(), buf.size()));
            if (!hex.empty()) {
                keys.push_back(hex);
            }
        }
    }
    return true;
}

std::string server_delta_stub_window_hash(const std::string & bytes) {
    if (bytes.size() < 4 + 32 + 1 || memcmp(bytes.data(), DELTA_STUB_MAGIC, 4) != 0 ||
            bytes.size() < 37 + (uint8_t) bytes[36]) {
        return "";
    }
    return bytes.substr(4, 32);
}

std::string server_delta_stub_session(const std::string & bytes) {
    return server_delta_stub_window_hash(bytes).empty() ? "" : bytes.substr(37, (uint8_t) bytes[36]);
}

server_delta_record_ptr server_delta_stub_decode(const std::string & bytes, const std::string & window) {
    if (server_delta_stub_window_hash(bytes).empty()) {
        return nullptr;
    }
    const size_t at = 37 + (uint8_t) bytes[36];
    size_t used = 0;
    auto rec = delta_deserialize_impl(bytes.data() + at, bytes.size() - at, &used);
    if (!rec || rec->n_tokens_rec != 0) {
        return nullptr;
    }
    const size_t rest = at + used;
    if (rest < bytes.size()) {
        // the media section: the chunk metadata the whole prompt's markers stand for
        if (bytes.size() - rest < 8 || memcmp(bytes.data() + rest, &DELTA_STUB_MEDIA_MAGIC, 4) != 0) {
            return nullptr;
        }
        delta_reader r { bytes.data() + rest + 4, bytes.data() + bytes.size() };
        uint32_t n_chunks = 0;
        if (!r.get(n_chunks) || n_chunks > (uint64_t) (r.end - r.p) / 8) {
            return nullptr;
        }
        struct chunk_ref {
            uint64_t start;
            std::string blob;
        };
        std::vector<chunk_ref> chunks;
        for (uint32_t i = 0; i < n_chunks; i++) {
            uint64_t start = 0, len = 0;
            if (!r.get(start) || !r.get(len) || (uint64_t) (r.end - r.p) < len) {
                return nullptr;
            }
            chunks.push_back({ start, std::string(r.p, (size_t) len) });
            r.p += len;
        }
        if (r.p != r.end) {
            return nullptr;
        }
        try {
            auto prompt = std::make_shared<server_tokens>();
            prompt->has_mtmd = true;
            size_t at_tok = 0;
            for (const auto & c : chunks) {
                if (c.start < at_tok || c.start > rec->extra.size()) {
                    return nullptr;
                }
                for (; at_tok < c.start; at_tok++) {
                    if (rec->extra[at_tok] == LLAMA_TOKEN_NULL) {
                        return nullptr;
                    }
                    prompt->push_back(rec->extra[at_tok]);
                }
                mtmd_input_chunk * ch = mtmd_input_chunk_load((const char *) c.blob.data(), c.blob.size());
                if (ch == nullptr) {
                    return nullptr;
                }
                const size_t n_tok = mtmd_input_chunk_get_n_tokens(ch);
                // [delta-media] the chunk is named to the store as the tokenizer names its own: the data another
                // prompt of this box still holds is then found by key instead of read as lost
                prompt->push_back_chunk(server_media_chunk(ch, mtmd_input_chunk_free));
                at_tok += n_tok;
            }
            for (; at_tok < rec->extra.size(); at_tok++) {
                if (rec->extra[at_tok] == LLAMA_TOKEN_NULL) {
                    return nullptr;
                }
                prompt->push_back(rec->extra[at_tok]);
            }
            rec->tokens = prompt->freeze();
            rec->media  = std::move(prompt);
        } catch (const std::exception &) {
            return nullptr;
        }
        rec->extra.clear();
        rec->n_tokens_rec = -1;
        rec->media_rec    = false;
    }
    const json side = json::parse_no_throw(window);
    if (side.is_discarded() || !side.is_object() || !side.contains("w") || !side.at("w").is_array() ||
            !side.contains("p") || !side.at("p").is_string()) {
        return nullptr;
    }
    rec->window     = side.at("w");
    rec->params_key = side.at("p").get<std::string>();
    if (rec->tokens) {
        rec->t_made_ms = rec->t_used_ms = delta_now_ms();
        return rec;
    }
    return server_delta_resolve(rec, server_tokens());
}

server_delta_record_ptr server_delta_resolve(const server_delta_record_ptr & rec, const server_tokens & entry_tokens) {
    if (!rec || rec->tokens) {
        return rec;
    }
    if ((size_t) rec->n_tokens_rec > entry_tokens.size()) {
        return nullptr;
    }
    server_tokens head;
    try {
        head = entry_tokens.clone();
        head.keep_first(rec->n_tokens_rec);
    } catch (const std::exception &) {
        return nullptr; // the cut falls inside a media chunk: not the tokens the record was written with
    }
    if (head.get_hash() != rec->hash_rec) {
        return nullptr;
    }
    auto out = std::make_shared<server_delta_record>(*rec);
    auto t = std::make_shared<llama_tokens>();
    t->reserve(head.size() + rec->extra.size());
    for (size_t i = 0; i < head.size(); i++) {
        t->push_back(head[i]);
    }
    t->insert(t->end(), rec->extra.begin(), rec->extra.end());
    if (rec->media_rec) {
        head.insert(rec->extra.data(), rec->extra.size());
        out->media = std::make_shared<const server_tokens>(std::move(head));
    }
    out->tokens = std::move(t);
    out->extra.clear();
    out->n_tokens_rec = -1;
    out->media_rec    = false;
    return out;
}

static const char * DELTA_ID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

static std::string delta_tag(uint64_t h) {
    std::string out(6, '0');
    for (int i = 0; i < 6; i++) {
        out[i] = DELTA_ID_CHARS[h % 62];
        h /= 62;
    }
    return out;
}

static const std::string & delta_boot_tag() {
    static const std::string tag = [] {
        std::random_device rd;
        return delta_tag(((uint64_t) rd() << 32) ^ rd() ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());
    }();
    return tag;
}

static std::string delta_backend_tag(const std::string & backend) {
    return delta_tag(std::hash<std::string>{}(backend) * 0x9E3779B97F4A7C15ull);
}

std::string server_delta_new_id(const std::string & backend) {
    std::random_device rd;
    std::mt19937_64 gen(((uint64_t) rd() << 32) ^ rd());
    std::string rnd(20, '0');
    for (auto & c : rnd) {
        c = DELTA_ID_CHARS[gen() % 62];
    }
    return "chatcmpl-" + delta_backend_tag(backend) + delta_boot_tag() + rnd;
}

namespace {
struct delta_finals {
    std::mutex                      mtx;
    std::deque<std::string>         order;
    std::unordered_set<std::string> ids;
};

delta_finals & finals() {
    static delta_finals f;
    return f;
}
}

void server_delta_note_final(const std::string & id) {
    auto & f = finals();
    std::lock_guard<std::mutex> lock(f.mtx);
    if (f.ids.insert(id).second) {
        f.order.push_back(id);
    }
    while (f.order.size() > 65536) {
        f.ids.erase(f.order.front());
        f.order.pop_front();
    }
}

static bool delta_was_final(const std::string & id) {
    auto & f = finals();
    std::lock_guard<std::mutex> lock(f.mtx);
    return f.ids.count(id) > 0;
}

std::string server_delta_unknown_cause(const std::string & id, const std::string & backend) {
    static const std::string prefix = "chatcmpl-";
    if (id.size() != prefix.size() + 32 || id.compare(0, prefix.size(), prefix) != 0) {
        return "never_seen";
    }
    if (id.compare(prefix.size(), 6, delta_backend_tag(backend)) != 0) {
        return "other_backend";
    }
    if (id.compare(prefix.size() + 6, 6, delta_boot_tag()) != 0) {
        return "restarted";
    }
    return delta_was_final(id) ? "evicted" : "cancelled";
}

//
// body bytes
//

static size_t json_skip_ws(std::string_view s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
        i++;
    }
    return i;
}

static size_t json_skip_string(std::string_view s, size_t i) {
    // s[i] == '"'
    for (i++; i < s.size(); i++) {
        if (s[i] == '\\') {
            i++;
        } else if (s[i] == '"') {
            return i + 1;
        }
    }
    return std::string::npos;
}

static size_t json_skip_value(std::string_view s, size_t i) {
    if (i >= s.size()) {
        return std::string::npos;
    }
    if (s[i] == '"') {
        return json_skip_string(s, i);
    }
    if (s[i] == '{' || s[i] == '[') {
        int depth = 0;
        while (i < s.size()) {
            const char c = s[i];
            if (c == '"') {
                i = json_skip_string(s, i);
                if (i == std::string::npos) {
                    return i;
                }
                continue;
            }
            if (c == '{' || c == '[') {
                depth++;
            } else if (c == '}' || c == ']') {
                if (--depth == 0) {
                    return i + 1;
                }
            }
            i++;
        }
        return std::string::npos;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') {
        i++;
    }
    return i;
}

// the element spans of the top-level array `key` of a JSON object body; false when the body has none
static bool delta_array_elements(std::string_view body, const char * key, std::vector<std::pair<size_t, size_t>> & out) {
    const std::string want = std::string("\"") + key + "\"";
    size_t i = json_skip_ws(body, 0);
    if (i >= body.size() || body[i] != '{') {
        return false;
    }
    i++;
    while (true) {
        i = json_skip_ws(body, i);
        if (i >= body.size() || body[i] != '"') {
            return false;
        }
        const size_t k_end = json_skip_string(body, i);
        if (k_end == std::string::npos) {
            return false;
        }
        const bool match = body.substr(i, k_end - i) == want;
        i = json_skip_ws(body, k_end);
        if (i >= body.size() || body[i] != ':') {
            return false;
        }
        i = json_skip_ws(body, i + 1);
        if (match) {
            if (i >= body.size() || body[i] != '[') {
                return false;
            }
            i++;
            while (true) {
                i = json_skip_ws(body, i);
                if (i >= body.size()) {
                    return false;
                }
                if (body[i] == ']') {
                    return true;
                }
                const size_t e = json_skip_value(body, i);
                if (e == std::string::npos) {
                    return false;
                }
                out.emplace_back(i, e);
                i = json_skip_ws(body, e);
                if (i < body.size() && body[i] == ',') {
                    i++;
                }
            }
        }
        i = json_skip_value(body, i);
        if (i == std::string::npos) {
            return false;
        }
        i = json_skip_ws(body, i);
        if (i < body.size() && body[i] == ',') {
            i++;
            continue;
        }
        return false;
    }
}

size_t server_delta_array_end(std::string_view body, const char * key) {
    std::vector<std::pair<size_t, size_t>> el;
    if (!delta_array_elements(body, key, el) || el.empty()) {
        return std::string::npos;
    }
    return el.back().second;
}

std::string server_delta_body_hash(std::string_view body) {
    const size_t end = server_delta_array_end(body, "messages");
    if (end == std::string::npos) {
        return "";
    }
    return hash_sha256_hex(body.data(), end);
}

// JSON text with its object keys sorted and integral floats written as integers: the same value however a client
// or a proxy serialized it. Text that is not JSON stays as it is
static void delta_canon_json(const json & j, std::string & out) {
    if (j.is_object()) {
        std::vector<std::string> keys;
        for (const auto & [k, v] : j.items()) {
            keys.push_back(k);
        }
        std::sort(keys.begin(), keys.end());
        out += '{';
        for (size_t i = 0; i < keys.size(); ++i) {
            out += (i ? "," : "") + json::make(keys[i]).dump() + ':';
            delta_canon_json(j.at(keys[i]), out);
        }
        out += '}';
    } else if (j.is_array()) {
        out += '[';
        for (size_t i = 0; i < j.size(); ++i) {
            out += i ? "," : "";
            delta_canon_json(j.at(i), out);
        }
        out += ']';
    } else if (j.is_number_float()) {
        const double d = j.get<double>();
        if (std::isfinite(d) && d == std::floor(d) && std::fabs(d) < 9.0e15) {
            out += std::to_string((long long) d);
        } else {
            out += j.dump();
        }
    } else {
        out += j.dump();
    }
}

static std::string delta_canon(const std::string & text) {
    if (text.empty()) {
        return text;
    }
    const json j = json::parse_no_throw(text);
    if (j.is_discarded()) {
        return text;
    }
    std::string out;
    delta_canon_json(j, out);
    return out;
}

std::string server_delta_params_key(const common_chat_templates_inputs & in, bool legacy) {
    const auto canon = [&](const std::string & v) { return legacy ? v : delta_canon(v); };
    std::string s;
    auto add = [&](const std::string & v) {
        s += std::to_string(v.size());
        s += ':';
        s += v;
    };
    for (const auto & t : in.tools) {
        add(t.name);
        add(t.description);
        add(canon(t.parameters));
        add(t.defer_loading ? "1" : "0");
    }
    add("|");
    add(std::to_string((int) in.tool_choice.mode));
    for (const auto & a : in.tool_choice.allowed) {
        add(a);
    }
    add(in.grammar);
    add(canon(in.json_schema));
    add(in.use_jinja ? "1" : "0");
    add(in.prompt_hints ? "1" : "0");
    add(in.parallel_tool_calls ? "1" : "0");
    add(std::to_string((int) in.reasoning_format));
    add(in.enable_thinking ? "1" : "0");
    add(in.force_pure_content ? "1" : "0");
    add(in.tool_grammar_lazy ? "1" : "0");
    add(in.tool_none_strip ? "1" : "0");
    add(in.add_bos ? "1" : "0");
    add(in.add_eos ? "1" : "0");
    for (const auto & [k, v] : in.chat_template_kwargs) {
        add(k);
        add(canon(v));
    }
    return hash_sha256_hex(s.data(), s.size());
}

bool server_delta_has_media(const json & messages) {
    for (const auto & m : messages) {
        if (!m.is_object()) {
            continue;
        }
        if (!m.contains("content") || !m.at("content").is_array()) {
            continue;
        }
        for (const auto & p : m.at("content")) {
            const std::string type = p.is_object() ? p.value("type", std::string()) : std::string();
            if (type != "text" && type != "input_text" && type != "output_text") {
                return true;
            }
        }
    }
    return false;
}

json server_delta_media_to_markers(const json & messages, const std::string & marker) {
    json out = messages;
    for (auto & m : out) {
        if (!m.is_object() || !m.contains("content") || !m.at("content").is_array()) {
            continue;
        }
        for (auto & p : m["content"]) {
            const std::string type = p.is_object() ? p.value("type", std::string()) : std::string();
            if (type == "image_url" || type == "input_audio" || type == "input_video" || type == "video_url") {
                p = json { { "type", "media_marker" }, { "text", marker } };
            }
        }
    }
    return out;
}

// [delta-media] the tokens of one text range: each media marker occurrence stands for its chunk group's tokens,
// the text the media tokenizer adds around the chunks included
static bool delta_text_media_tokens(const llama_vocab * vocab, const std::string & text, size_t from, size_t to,
                                    bool parse_special, const std::string & marker,
                                    const std::vector<size_t> & group_ntok, size_t & next, size_t & n_tokens) {
    n_tokens = 0;
    if (from > to || to > text.size()) {
        return false;
    }
    size_t pos = from;
    while (pos < to) {
        const size_t hit = marker.empty() ? std::string::npos : text.find(marker, pos);
        if (hit == std::string::npos || hit >= to || hit + marker.size() > to) {
            break;
        }
        if (hit > pos) {
            llama_tokens t = tokenize_part_cached(vocab, text.substr(pos, hit - pos), parse_special);
            n_tokens += t.size();
        }
        if (next >= group_ntok.size()) {
            return false;
        }
        n_tokens += group_ntok[next++];
        pos = hit + marker.size();
    }
    if (pos < to) {
        llama_tokens t = tokenize_part_cached(vocab, text.substr(pos, to - pos), parse_special);
        n_tokens += t.size();
    }
    return true;
}

struct delta_media_layout_group {
    size_t first = 0; // first chunk token index
    size_t end   = 0; // one past the last chunk token
    std::vector<server_media_ref> refs;
};

static std::vector<delta_media_layout_group> delta_layout_groups(
        const std::vector<std::pair<size_t, server_media_ref>> & layout, size_t expected) {
    std::vector<delta_media_layout_group> out;
    if (expected == 0) {
        return out;
    }
    if (layout.size() == expected) {
        for (const auto & [idx, ref] : layout) {
            delta_media_layout_group g;
            g.first = idx;
            g.end   = idx + mtmd_input_chunk_get_n_tokens(ref.get());
            g.refs.push_back(ref);
            out.push_back(std::move(g));
        }
        return out;
    }
    for (size_t i = 0; i < layout.size(); ) {
        delta_media_layout_group g;
        g.first = layout[i].first;
        g.end   = layout[i].first + mtmd_input_chunk_get_n_tokens(layout[i].second.get());
        g.refs.push_back(layout[i].second);
        const char * id = mtmd_input_chunk_get_id(layout[i].second.get());
        const std::string sid = id != nullptr ? id : "";
        size_t j = i + 1;
        if (!sid.empty()) {
            while (j < layout.size()) {
                const char * idj = mtmd_input_chunk_get_id(layout[j].second.get());
                if (idj == nullptr || sid != idj) {
                    break;
                }
                g.end = layout[j].first + mtmd_input_chunk_get_n_tokens(layout[j].second.get());
                g.refs.push_back(layout[j].second);
                j++;
            }
        }
        out.push_back(std::move(g));
        i = j;
    }
    return out;
}

// [delta-media] a tokenized prompt laid back over its text: each text segment's token span and each marker
// occurrence's span, the text the media tokenizer adds around the chunks included
struct delta_media_seg {
    size_t      char_start = 0;
    size_t      char_end   = 0;
    size_t      tok_start  = 0;
    size_t      tok_end    = 0;
    bool        is_media   = false;
    bool        is_input   = false;
    std::string text;
    llama_tokens toks;
};

static std::vector<delta_media_seg> delta_media_segments(
        const llama_vocab * vocab, const server_tokens & tokens, const common_chat_prompt & prompt,
        const std::string & marker) {
    std::vector<delta_media_seg> segs;
    size_t char_pos = 0;
    for (const auto & part : prompt.parts) {
        size_t start = 0;
        if (!marker.empty()) {
            size_t pos;
            while ((pos = part.text.find(marker, start)) != std::string::npos) {
                if (pos > start) {
                    delta_media_seg s;
                    s.char_start = char_pos;
                    s.text       = part.text.substr(start, pos - start);
                    s.char_end   = char_pos + s.text.size();
                    s.is_input   = part.is_input();
                    s.toks       = tokenize_part_cached(vocab, s.text, !s.is_input);
                    char_pos     = s.char_end;
                    segs.push_back(std::move(s));
                }
                delta_media_seg m;
                m.char_start = char_pos;
                m.char_end   = char_pos + marker.size();
                m.is_media   = true;
                segs.push_back(std::move(m));
                char_pos += marker.size();
                start     = pos + marker.size();
            }
        }
        if (start < part.text.size()) {
            delta_media_seg s;
            s.char_start = char_pos;
            s.text       = part.text.substr(start);
            s.char_end   = char_pos + s.text.size();
            s.is_input   = part.is_input();
            s.toks       = tokenize_part_cached(vocab, s.text, !s.is_input);
            char_pos     = s.char_end;
            segs.push_back(std::move(s));
        }
    }
    size_t n_mark = 0;
    for (const auto & s : segs) {
        if (s.is_media) {
            n_mark++;
        }
    }
    const auto layout = tokens.media_chunks();
    const auto groups = delta_layout_groups(layout, n_mark);
    if (groups.size() != n_mark) {
        return {};
    }
    size_t cursor = 0;
    const auto skip_chunk = [&](size_t p) -> size_t {
        auto it = std::upper_bound(layout.begin(), layout.end(), p,
            [](size_t v, const std::pair<size_t, server_media_ref> & e) { return v < e.first; });
        if (it != layout.begin()) {
            auto prev = std::prev(it);
            const size_t end = prev->first + mtmd_input_chunk_get_n_tokens(prev->second.get());
            if (p < end) {
                return end;
            }
        }
        return p;
    };
    for (auto & s : segs) {
        if (s.is_media) {
            continue;
        }
        if (s.toks.empty()) {
            s.tok_start = s.tok_end = cursor;
            continue;
        }
        size_t p = cursor;
        bool found = false;
        while (p + s.toks.size() <= tokens.size()) {
            p = skip_chunk(p);
            if (p + s.toks.size() > tokens.size()) {
                break;
            }
            bool eq = true;
            for (size_t k = 0; k < s.toks.size(); k++) {
                if (tokens[p + k] != s.toks[k]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                s.tok_start = p;
                s.tok_end   = p + s.toks.size();
                cursor      = s.tok_end;
                found       = true;
                break;
            }
            p++;
        }
        if (!found) {
            return {};
        }
    }
    size_t base_start = 0;
    if (llama_vocab_get_add_bos(vocab) && tokens.size() > 0 && tokens[0] == llama_vocab_bos(vocab)) {
        base_start = 1;
    }
    size_t base_end = tokens.size();
    if (llama_vocab_get_add_eos(vocab) && tokens.size() > base_start && tokens[tokens.size() - 1] == llama_vocab_eos(vocab)) {
        base_end--;
    }
    size_t k = 0;
    for (size_t i = 0; i < segs.size(); ) {
        if (!segs[i].is_media) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < segs.size() && segs[j].is_media) {
            j++;
        }
        size_t start = base_start;
        for (size_t p = i; p-- > 0; ) {
            if (!segs[p].is_media) {
                start = segs[p].tok_end;
                break;
            }
        }
        size_t end = base_end;
        for (size_t p = j; p < segs.size(); p++) {
            if (!segs[p].is_media && !segs[p].toks.empty()) {
                end = segs[p].tok_start;
                break;
            }
        }
        for (size_t m = i; m < j; m++) {
            segs[m].tok_start = start;
            segs[m].tok_end   = (m + 1 < j) ? groups[k + 1].first : end;
            start             = segs[m].tok_end;
            k++;
        }
        i = j;
    }
    k = 0;
    for (const auto & s : segs) {
        if (!s.is_media) {
            continue;
        }
        if (s.tok_start > s.tok_end || s.tok_end > tokens.size() || s.tok_end <= s.tok_start ||
                groups[k].first < s.tok_start || groups[k].end > s.tok_end) {
            return {};
        }
        k++;
    }
    return segs;
}

static std::vector<size_t> delta_media_ntok(const std::vector<delta_media_seg> & segs) {
    std::vector<size_t> out;
    for (const auto & s : segs) {
        if (s.is_media) {
            out.push_back(s.tok_end - s.tok_start);
        }
    }
    return out;
}

static int32_t delta_media_token_at(const llama_vocab * vocab, const std::vector<delta_media_seg> & segs,
                                    const server_tokens & tokens, size_t char_pos) {
    for (const auto & s : segs) {
        if (char_pos < s.char_start) {
            return (int32_t) s.tok_start;
        }
        if (char_pos < s.char_end) {
            if (s.is_media) {
                return (int32_t) s.tok_start;
            }
            const size_t n = char_pos - s.char_start;
            if (n == 0) {
                return (int32_t) s.tok_start;
            }
            return (int32_t) (s.tok_start + tokenize_part_cached(vocab, s.text.substr(0, n), !s.is_input).size());
        }
        if (char_pos == s.char_end) {
            return (int32_t) s.tok_end;
        }
    }
    return (int32_t) tokens.size();
}

std::vector<size_t> server_delta_marker_ntok(const llama_vocab * vocab, const server_tokens & tokens,
                                             const common_chat_prompt & prompt, const std::string & marker) {
    const auto segs = delta_media_segments(vocab, tokens, prompt, marker);
    if (segs.empty()) {
        return {};
    }
    return delta_media_ntok(segs);
}

bool server_delta_media_tokens(const llama_vocab * vocab, const common_chat_prompt & prompt, size_t from, size_t to,
                               const std::string & marker, const std::vector<size_t> & group_ntok, size_t & next,
                               size_t & n_tokens) {
    n_tokens = 0;
    size_t at = 0;
    for (const auto & part : prompt.parts) {
        const size_t end = at + part.text.size();
        const size_t a   = std::max(from, at);
        const size_t b   = std::min(to, end);
        if (a < b) {
            size_t n = 0;
            if (!delta_text_media_tokens(vocab, part.text, a - at, b - at, !part.is_input(), marker, group_ntok,
                                         next, n)) {
                return false;
            }
            n_tokens += n;
        }
        at = end;
    }
    return true;
}

bool server_delta_part_ntok(const llama_vocab * vocab, const common_chat_prompt & prompt, const std::string & marker,
                            const std::vector<size_t> & marker_ntok, std::vector<size_t> & out) {
    out.clear();
    size_t next = 0;
    for (const auto & part : prompt.parts) {
        size_t n = 0;
        if (!delta_text_media_tokens(vocab, part.text, 0, part.text.size(), !part.is_input(), marker, marker_ntok,
                                     next, n)) {
            return false;
        }
        out.push_back(n);
    }
    return next == marker_ntok.size();
}

static std::string delta_role(const json & m) {
    return m.is_object() ? m.value("role", std::string()) : std::string();
}

server_delta_window server_delta_select_window(const json & msgs) {
    server_delta_window w;
    const size_t n = msgs.size();
    size_t nh = 0;
    while (nh < n && (delta_role(msgs[nh]) == "system" || delta_role(msgs[nh]) == "developer")) {
        nh++;
    }
    size_t rs = nh;
    for (size_t i = n; i-- > nh; ) {
        if (delta_role(msgs[i]) == "assistant") {
            rs = i;
            break;
        }
    }
    const size_t rs2 = rs > nh ? rs - 1 : rs;
    size_t anchor = std::string::npos;
    for (size_t i = rs2; i-- > nh; ) {
        if (delta_role(msgs[i]) == "user") {
            anchor = i;
            break;
        }
    }
    for (size_t i = 0; i < nh; i++) {
        w.msgs.push_back(msgs[i]);
    }
    if (anchor != std::string::npos) {
        w.msgs.push_back(msgs[anchor]);
    }
    for (size_t i = rs2; i < n; i++) {
        w.msgs.push_back(msgs[i]);
    }
    w.n_keep = nh + (anchor != std::string::npos ? 1 : 0);
    w.n_drop = rs - rs2;
    return w;
}

//
// renders
//

static common_chat_prompt delta_apply(const common_chat_templates * tmpls, const common_chat_templates_inputs & in) {
    return common_chat_templates_apply(tmpls, in).prompt;
}

static bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// the parts of p from char pos on; a part cut by pos keeps its end
static common_chat_prompt delta_prompt_from(const common_chat_prompt & p, size_t pos) {
    common_chat_prompt out;
    size_t at = 0;
    for (const auto & part : p.parts) {
        const size_t end = at + part.text.size();
        if (end > pos) {
            out.append(part.text.substr(pos > at ? pos - at : 0), part.mark);
        }
        at = end;
    }
    return out;
}

static bool delta_same_parts(const common_chat_prompt & a, const common_chat_prompt & b) {
    if (a.parts.size() != b.parts.size()) {
        return false;
    }
    for (size_t i = 0; i < a.parts.size(); i++) {
        if (a.parts[i].mark != b.parts[i].mark || a.parts[i].text != b.parts[i].text) {
            return false;
        }
    }
    return true;
}

common_chat_prompt server_delta_chat_prompt(const common_chat_session & session, bool single) {
    return single ? common_chat_prompt(session.prompt().str()) : session.prompt();
}

// texts of the tokens the tokenizer splits a text at before anything else, when special tokens are parsed
static const std::vector<std::string> & delta_special_texts(const llama_vocab * vocab) {
    static std::mutex mtx;
    static std::map<const llama_vocab *, std::vector<std::string>> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(vocab);
    if (it != cache.end()) {
        return it->second;
    }
    std::vector<std::string> out;
    const int32_t n = llama_vocab_n_tokens(vocab);
    for (llama_token id = 0; id < n; id++) {
        if (llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) {
            const char * t = llama_vocab_get_text(vocab, id);
            if (t != nullptr && *t != 0) {
                out.emplace_back(t);
            }
        }
    }
    return cache.emplace(vocab, std::move(out)).first->second;
}

// the start of the last special token in text, npos when the last `window` chars hold none. A text cut there
// tokenizes the same on both sides as whole: the tokenizer splits at special tokens before anything else
static size_t delta_last_special(const llama_vocab * vocab, std::string_view text, size_t window = 1 << 16) {
    size_t best = std::string::npos;
    const size_t lo = text.size() > window ? text.size() - window : 0;
    const std::string_view tail = text.substr(lo);
    for (const auto & sp : delta_special_texts(vocab)) {
        const size_t at = tail.rfind(sp);
        if (at != std::string::npos && (best == std::string::npos || lo + at > best)) {
            best = lo + at;
        }
    }
    return best;
}

// the starts of the last special tokens before `end`, nearest first, at most n
static std::vector<size_t> delta_specials_before(const llama_vocab * vocab, std::string_view text, size_t end, size_t n,
                                                 size_t window = 1 << 16) {
    std::vector<size_t> out;
    const size_t lo = end > window ? end - window : 0;
    while (out.size() < n && end > lo) {
        const size_t at = delta_last_special(vocab, text.substr(lo, end - lo), end - lo);
        if (at == std::string::npos) {
            break;
        }
        out.push_back(lo + at);
        end = lo + at;
    }
    return out;
}

// single: seam and cuts of a text tokenized as one string, whose tokens up to its end number n_through_end, and
// whose history ends at hist_end. Without a special token the text start is the only cut, when it is a clean one
static bool delta_single_cuts(const llama_vocab * vocab, const std::string & text, size_t hist_end, int32_t n_through_end,
                              bool start_is_clean, server_delta_record & rec,
                              const server_delta_media_view * media = nullptr) {
    (void) start_is_clean;
    std::vector<size_t> at = delta_specials_before(vocab, text, hist_end, 4);
    if (at.empty()) {
        return false; // a vocab without special tokens in the template: the seam is the whole text
    }
    const bool has_media = media != nullptr && !media->marker.empty() && !media->marker_ntok.empty();
    const auto count_range = [&](size_t from, size_t to) -> int32_t {
        if (!has_media) {
            return (int32_t) tokenize_part_cached(vocab, text.substr(from, to - from), true).size();
        }
        size_t next = 0;
        for (size_t p = 0; (p = text.find(media->marker, p)) != std::string::npos && p < from; p += media->marker.size()) {
            next++;
        }
        size_t n = 0;
        delta_text_media_tokens(vocab, text, from, to, true, media->marker, media->marker_ntok, next, n);
        return (int32_t) n;
    };
    // tokens from each cut to the end, nearest cut first: a cut is clean, so the counts add up segment by segment
    std::vector<int32_t> after(at.size());
    int32_t n = count_range(at[0], text.size());
    after[0] = n;
    for (size_t i = 1; i < at.size(); i++) {
        n += count_range(at[i], at[i - 1]);
        after[i] = n;
    }
    const size_t far = at.back();
    rec.seam      = text.substr(far, hist_end - far);
    rec.seam_mark = 0;
    rec.n_seam    = -1;
    rec.single    = true;
    rec.cuts.clear();
    for (size_t i = at.size(); i-- > 0; ) {
        rec.cuts.emplace_back((int32_t) (at[i] - far), n_through_end - after[i]);
    }
    rec.n_stable = rec.cuts.back().second;
    return rec.n_stable >= 0 && rec.cuts.front().second >= 0;
}

// cut the generation prompt (suffix) off the end of parts; the last part left is the seam. With single, the seam
// starts at the last special token instead of at the part start, so it stays short
static bool delta_cut_seam(
        const llama_vocab *                          vocab,
        bool                                         single,
        const std::vector<common_chat_prompt_part> & parts,
        const std::vector<size_t> *                  ntok,    // per-part token counts, or null to count from the end
        int32_t                                      base,    // tokens before parts[0] (with ntok), or after the last
        const std::string &                          suffix,  // part (without: the prompt's count without EOS)
        server_delta_record &                        rec,
        bool                                         start_clean = false,
        const server_delta_media_view *              media = nullptr) {
    size_t total = 0;
    for (const auto & p : parts) {
        total += p.text.size();
    }
    if (suffix.size() >= total) {
        return false;
    }
    const size_t cut = total - suffix.size();

    size_t at = 0;
    size_t k  = std::string::npos;
    size_t start_k = 0;
    for (size_t j = 0; j < parts.size(); j++) {
        const size_t end = at + parts[j].text.size();
        if (k == std::string::npos && at < cut && cut <= end) {
            k = j;
            start_k = at;
        }
        // the text after the cut must be the generation prompt
        if (end > cut) {
            const size_t from = cut > at ? cut - at : 0;
            if (parts[j].text.compare(from, std::string::npos, suffix, (at + from) - cut, end - (at + from)) != 0) {
                return false;
            }
        }
        at = end;
    }
    if (k == std::string::npos) {
        return false;
    }

    auto count = [&](size_t j) -> int32_t {
        return ntok ? (int32_t) (*ntok)[j] : (int32_t) tokenize_part_cached(vocab, parts[j].text, !parts[j].is_input()).size();
    };
    // tokens before part k and through part k: from the front with the counts, else from the end
    int32_t n_after_k = 0;
    for (size_t j = k + 1; j < parts.size(); j++) {
        n_after_k += count(j);
    }
    int32_t n_through_k = 0;
    if (ntok) {
        n_through_k = base;
        for (size_t j = 0; j <= k; j++) {
            n_through_k += (int32_t) (*ntok)[j];
        }
    } else {
        n_through_k = base - n_after_k;
    }

    rec.seam      = parts[k].text.substr(0, cut - start_k);
    rec.seam_mark = parts[k].mark;
    rec.single    = single;
    if (single && parts.size() == 1 && parts[k].mark == 0 &&
        delta_single_cuts(vocab, parts[k].text, cut - start_k, n_through_k, start_clean, rec, media)) {
        return true;
    }
    rec.cuts.clear();
    {
        const int32_t n_k = count(k);
        rec.n_stable = n_through_k - n_k;
        rec.n_seam   = cut - start_k == parts[k].text.size() ? n_k : -1;
    }
    return rec.n_stable >= 0;
}

server_delta_record_ptr server_delta_record_full(
        const llama_vocab *           vocab,
        const common_chat_session &   session,
        const common_chat_prompt &    prompt,
        bool                          single,
        const server_delta_window &   win,
        size_t                        n_hist,
        std::shared_ptr<const llama_tokens> tokens,
        const std::vector<size_t> *   part_ntok,
        const common_chat_msg_spans & spans,
        std::string &                 why,
        const server_delta_media_view * media) {
    if (!session.has_template() || session.templates() == nullptr) {
        why = "no_template";
        return nullptr;
    }
    const auto & in = session.templates_inputs();
    if (in.continue_final_message != COMMON_CHAT_CONTINUATION_NONE) {
        why = "continuation";
        return nullptr;
    }

    // without a generation prompt (a prefill-only extension) the history ends where the prompt ends
    std::string suffix;
    if (in.add_generation_prompt) try {
        common_chat_templates_inputs w_in = in;
        w_in.messages = common_chat_msgs_parse_oaicompat(win.msgs);
        const std::string gen = delta_apply(session.templates(), w_in).str();
        w_in.add_generation_prompt = false;
        const std::string nogen = delta_apply(session.templates(), w_in).str();
        if (!starts_with(gen, nogen)) {
            why = "prefix_changed";
            return nullptr;
        }
        suffix = gen.substr(nogen.size());
    } catch (const std::exception & e) {
        why = std::string("render_error: ") + e.what();
        return nullptr;
    }

    auto rec = std::make_shared<server_delta_record>();
    if (media != nullptr) {
        // [delta-media] every marker in the prompt must stand for the chunk group it was counted as
        const std::string text = prompt.str();
        size_t n_mark = 0;
        if (!media->marker.empty()) {
            for (size_t p = 0; (p = text.find(media->marker, p)) != std::string::npos; p += media->marker.size()) {
                n_mark++;
            }
        }
        if (n_mark != media->marker_ntok.size() || part_ntok == nullptr || part_ntok->size() != prompt.parts.size()) {
            why = "media_mismatch";
            return nullptr;
        }
    }
    const int32_t n_bos = llama_vocab_get_add_bos(vocab) ? 1 : 0;
    const int32_t n_eos = llama_vocab_get_add_eos(vocab) ? 1 : 0;
    const int32_t base  = part_ntok ? n_bos : (int32_t) tokens->size() - n_eos;
    if (!delta_cut_seam(vocab, single, prompt.parts, part_ntok, base, suffix, *rec, false, media)) {
        why = "generation_prompt_not_a_suffix";
        return nullptr;
    }
    rec->params_key = server_delta_params_key(in);
    // [token-share] the caller's list, not a copy of it: the task that runs the prompt and this record ride one list
    rec->tokens     = std::move(tokens);
    rec->window     = win.msgs;
    rec->n_keep     = win.n_keep;
    rec->n_drop     = win.n_drop;
    rec->n_hist     = n_hist;
    rec->spans      = spans;
    rec->t_made_ms  = rec->t_used_ms = delta_now_ms();
    return rec;
}

server_delta_record_ptr server_delta_record_full(
        const llama_vocab *          vocab,
        const common_chat_session &  session,
        const common_chat_prompt &   prompt,
        bool                         single,
        const json &                 messages,
        std::shared_ptr<const llama_tokens> tokens,
        const std::vector<size_t> &  part_ntok,
        std::string &                why) {
    if (server_delta_has_media(messages)) {
        why = "media";
        return nullptr;
    }
    return server_delta_record_full(vocab, session, prompt, single, server_delta_select_window(messages),
                                    messages.size(), std::move(tokens), &part_ntok, session.message_spans(), why);
}

bool server_delta_window_from_body(std::string_view body, server_delta_window & win, size_t & n_hist) {
    // only the elements the window needs are parsed
    std::vector<std::pair<size_t, size_t>> el;
    if (!delta_array_elements(body, "messages", el) || el.empty()) {
        return false;
    }
    n_hist = el.size();
    std::vector<json> cache(el.size());
    std::vector<bool> parsed(el.size(), false);
    auto msg = [&](size_t i) -> const json & {
        if (!parsed[i]) {
            cache[i]  = json::parse(std::string(body.substr(el[i].first, el[i].second - el[i].first)));
            parsed[i] = true;
        }
        return cache[i];
    };
    const size_t n = el.size();
    size_t nh = 0;
    while (nh < n && (delta_role(msg(nh)) == "system" || delta_role(msg(nh)) == "developer")) {
        nh++;
    }
    size_t rs = nh;
    for (size_t i = n; i-- > nh; ) {
        if (delta_role(msg(i)) == "assistant") {
            rs = i;
            break;
        }
    }
    const size_t rs2 = rs > nh ? rs - 1 : rs;
    size_t anchor = std::string::npos;
    for (size_t i = rs2; i-- > nh; ) {
        if (delta_role(msg(i)) == "user") {
            anchor = i;
            break;
        }
    }
    win = server_delta_window();
    for (size_t i = 0; i < nh; i++) {
        win.msgs.push_back(msg(i));
    }
    if (anchor != std::string::npos) {
        win.msgs.push_back(msg(anchor));
    }
    for (size_t i = rs2; i < n; i++) {
        win.msgs.push_back(msg(i));
    }
    win.n_keep = nh + (anchor != std::string::npos ? 1 : 0);
    win.n_drop = rs - rs2;
    return !server_delta_has_media(win.msgs);
}

// [delta-media] the marker text a record's window carries: the marker its own request rendered
static std::string delta_window_marker(const json & window) {
    for (const auto & m : window) {
        if (!m.is_object() || !m.contains("content") || !m.at("content").is_array()) {
            continue;
        }
        for (const auto & p : m.at("content")) {
            if (p.is_object() && p.value("type", std::string()) == "media_marker") {
                return p.value("text", std::string());
            }
        }
    }
    return std::string();
}

static void delta_replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty() || from == to) {
        return;
    }
    for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) {
        s.replace(p, from.size(), to);
    }
}

static bool delta_tokens_append_slice(server_tokens & out, const server_tokens & src, size_t from, size_t to) {
    if (to < from || to > src.size()) {
        return false;
    }
    size_t pos = from;
    for (const auto & [idx, ref] : src.media_chunks()) {
        const size_t n = mtmd_input_chunk_get_n_tokens(ref.get());
        if (idx + n <= from) {
            continue;
        }
        if (idx >= to) {
            break;
        }
        if (idx < from || idx + n > to) {
            return false;
        }
        for (size_t j = pos; j < idx; j++) {
            out.push_back(src[j]);
        }
        out.push_back(ref);
        pos = idx + n;
    }
    for (size_t j = pos; j < to; j++) {
        out.push_back(src[j]);
    }
    return true;
}

static bool delta_tokens_slice(const server_tokens & src, size_t from, size_t to, server_tokens & out) {
    out = server_tokens();
    out.has_mtmd = src.has_mtmd;
    return delta_tokens_append_slice(out, src, from, to);
}

// [delta-media] the token index after consuming `text` from `start_tok` in a tokenized prompt: the text pieces
// around the markers are found in order, the tokens the media tokenizer adds around the chunks skipped with them
static size_t delta_media_consume_text(const llama_vocab * vocab, const server_tokens & tokens, size_t start_tok,
                                       const std::string & text, const std::string & marker, bool parse_special) {
    size_t cursor = start_tok;
    size_t pos    = 0;
    while (pos < text.size()) {
        const size_t hit = marker.empty() ? std::string::npos : text.find(marker, pos);
        const size_t end = hit == std::string::npos ? text.size() : hit;
        if (end > pos) {
            const llama_tokens seq = tokenize_part_cached(vocab, text.substr(pos, end - pos), parse_special);
            if (!seq.empty()) {
                size_t p = cursor;
                bool found = false;
                while (p + seq.size() <= tokens.size()) {
                    bool eq = true;
                    for (size_t k = 0; k < seq.size(); k++) {
                        if (tokens[p + k] != seq[k]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        cursor = p + seq.size();
                        found  = true;
                        break;
                    }
                    p++;
                }
                if (!found) {
                    return std::string::npos;
                }
            }
        }
        if (hit == std::string::npos) {
            break;
        }
        pos = hit + marker.size();
    }
    return cursor;
}

static common_chat_prompt delta_prompt_range(const std::vector<common_chat_prompt_part> & parts, size_t from, size_t to) {
    common_chat_prompt out;
    size_t at = 0;
    for (const auto & p : parts) {
        const size_t end = at + p.text.size();
        if (end > from && at < to) {
            const size_t a = from > at ? from - at : 0;
            const size_t b = to < end ? to - at : p.text.size();
            if (b > a) {
                out.append(p.text.substr(a, b - a), p.mark);
            }
        }
        at = end;
    }
    return out;
}

server_delta_compose server_delta_compose_prompt(
        const llama_vocab *         vocab,
        const server_delta_record & prev,
        const common_chat_session & session,
        const json &                tail,
        mtmd_context *              mctx,
        const std::vector<raw_buffer> & files,
        const mtmd_helper_init_opt & init_opt) {
    server_delta_compose out;
    const int64_t t0 = ggml_time_us();

    const auto * tmpls = session.templates();
    const auto & in    = session.templates_inputs();
    const size_t n_win = prev.window.size();
    if (tmpls == nullptr || in.messages.size() != n_win + tail.size()) {
        out.refuse = "render_error";
        out.detail = "the session does not hold the window and the new messages";
        return out;
    }

    const common_chat_prompt & full = session.prompt();
    common_chat_prompt tail_p;
    std::string        hist_s;
    std::string        gen_suffix;
    std::string        close_text; // the last message the server continues: its render as a message of history
    size_t             close_at   = 0; // where that render starts in the prompt the request tokenized
    bool               cont_rec   = false;
    bool               can_record = false;
    // where the new text starts in the window render, and what of the previous prompt goes before it
    size_t      tail_start = 0;
    const std::string marker = session.media_marker();
    std::string seam_text  = prev.seam;
    {
        // the window's markers are the request's own marker; the seam was written with the previous request's
        const std::string old_marker = delta_window_marker(prev.window);
        if (!marker.empty() && old_marker.size() == marker.size()) {
            delta_replace_all(seam_text, old_marker, marker);
        }
    }
    const std::string seam_norm = seam_text;
    int32_t     seam_base  = prev.n_stable;
    int32_t     seam_ntok  = prev.n_seam;
    size_t      cut_off    = 0; // single: the chosen cut, as an offset into prev.seam
    std::string full_s;

    // single: the deepest cut at or before the first character where the new render departs from the history's
    // render. A template that rewrites the end of the last message (a trailer after the last non-assistant message)
    // resumes at the special token before it
    auto pick_cut = [&](const std::string & hist, const std::string & fulls, size_t & at, size_t & j) -> bool {
        size_t d = 0;
        while (d < hist.size() && d < fulls.size() && hist[d] == fulls[d]) {
            d++;
        }
        for (size_t i = prev.cuts.size(); i-- > 0; ) {
            // the window's render ends with the history text after this cut, and the new render keeps it up to the cut
            const size_t n = seam_norm.size() - (size_t) prev.cuts[i].first;
            if (hist.size() < n || hist.compare(hist.size() - n, n, seam_norm, prev.cuts[i].first, n) != 0) {
                return false;
            }
            if (hist.size() - n <= d) {
                at = hist.size() - n;
                j  = i;
                return true;
            }
        }
        return false;
    };
    try {
        full_s = full.str();

        common_chat_templates_inputs w_in = in;
        w_in.messages.resize(n_win);
        w_in.add_generation_prompt  = false;
        w_in.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
        hist_s = delta_apply(tmpls, w_in).str();
        if (prev.single && !prev.cuts.empty()) {
            size_t j = 0;
            if (!pick_cut(hist_s, full_s, tail_start, j)) {
                out.refuse = "prefix_changed";
                out.detail = "the new messages change how the earlier ones render";
                return out;
            }
            cut_off   = prev.cuts[j].first;
            seam_text.clear();
            seam_base = prev.cuts[j].second;
            seam_ntok = 0;
            tail_p = common_chat_prompt(full_s.substr(tail_start));
        } else {
            if (!starts_with(full_s, hist_s)) {
                out.refuse = "prefix_changed";
                out.detail = "the new messages change how the earlier ones render";
                return out;
            }
            tail_start = hist_s.size();
            tail_p = delta_prompt_from(full, hist_s.size());
            if (prev.single && !tail_p.parts.empty()) {
                tail_p = common_chat_prompt(tail_p.str());
            }
        }

        if (!in.add_generation_prompt && in.continue_final_message == COMMON_CHAT_CONTINUATION_NONE) {
            can_record = true;
        } else if (in.add_generation_prompt && in.continue_final_message == COMMON_CHAT_CONTINUATION_NONE) {
            common_chat_templates_inputs n_in = in;
            n_in.add_generation_prompt = false;
            const std::string nogen = delta_apply(tmpls, n_in).str();
            if (starts_with(full_s, nogen) && nogen.size() >= tail_start) {
                gen_suffix = full_s.substr(nogen.size());
                can_record = true;
            }
        } else if (prev.single) {
            // a trailing assistant message the server continues: the prompt ends inside that message, and the
            // render that reads it whole starts where the prompt left it and writes it as history would. That
            // render is the seam, so the record names the prompt up to it and the next turn resumes there
            common_chat_templates_inputs n_in = in;
            n_in.add_generation_prompt  = false;
            n_in.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
            n_in.messages.pop_back();
            const std::string head = delta_apply(tmpls, n_in).str();
            n_in.messages = in.messages;
            const std::string whole = delta_apply(tmpls, n_in).str();
            if (starts_with(full_s, head) && starts_with(whole, head)) {
                close_at   = head.size();
                close_text = whole.substr(close_at);
                cont_rec   = true;
                can_record = true;
            }
        }

        // the same tail from a window one message shorter: a template that reads further back than the window
        // renders it differently, and then the window is not enough
        if (prev.n_drop > 0 && n_win > prev.n_keep + prev.n_drop) {
            common_chat_templates_inputs c_in = in;
            c_in.messages.erase(c_in.messages.begin() + prev.n_keep, c_in.messages.begin() + prev.n_keep + prev.n_drop);
            const common_chat_prompt c_full = delta_apply(tmpls, c_in);
            common_chat_templates_inputs c_w = c_in;
            c_w.messages.resize(n_win - prev.n_drop);
            c_w.add_generation_prompt  = false;
            c_w.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
            const std::string c_hist = delta_apply(tmpls, c_w).str();
            const std::string c_full_s = c_full.str();
            bool same = false;
            if (prev.single && !prev.cuts.empty()) {
                size_t c_at = 0, c_j = 0;
                const size_t n = prev.seam.size() - cut_off;
                same = pick_cut(c_hist, c_full_s, c_at, c_j) && c_hist.size() >= n && c_hist.size() - n <= c_at &&
                       c_full_s.compare(c_hist.size() - n, std::string::npos, full_s, tail_start, std::string::npos) == 0;
            } else {
                common_chat_prompt c_tail = delta_prompt_from(c_full, c_hist.size());
                if (prev.single && !c_tail.parts.empty()) {
                    c_tail = common_chat_prompt(c_tail.str());
                }
                same = starts_with(c_full_s, c_hist) && delta_same_parts(c_tail, tail_p);
            }
            if (!same) {
                out.refuse = "template_unsafe";
                out.detail = "the new messages render differently with a shorter history";
                return out;
            }
        }
    } catch (const std::exception & e) {
        out.refuse = "render_error";
        out.detail = e.what();
        return out;
    }
    const int64_t t1 = ggml_time_us();

    // the prompt: the previous one up to the seam part, then the seam and the new parts as the full render splits them
    const auto & prev_toks = *prev.tokens;
    const bool media_mode = prev.media != nullptr || !files.empty();
    size_t region_start = tail_start;
    if (media_mode && !(prev.single && !prev.cuts.empty())) {
        if (tail_start < seam_text.size() ||
                full_s.compare(tail_start - seam_text.size(), seam_text.size(), seam_text) != 0) {
            out.refuse = "prefix_changed";
            out.detail = "the previous seam is not the end of the window's render";
            return out;
        }
        region_start = tail_start - seam_text.size();
    }

    std::vector<common_chat_prompt_part> q;
    std::vector<size_t>                  qn;
    std::vector<size_t>                  q_ntok;
    server_tokens                        qslice;
    std::vector<delta_media_seg>         qsegs;
    bool                                 have_qsegs = false;
    size_t first = 0;
    if (!tail_p.parts.empty() && tail_p.parts[0].mark == prev.seam_mark) {
        q.push_back({ seam_text + tail_p.parts[0].text, prev.seam_mark });
        first = 1;
    } else {
        q.push_back({ seam_text, prev.seam_mark });
    }
    for (size_t j = first; j < tail_p.parts.size(); j++) {
        q.push_back(tail_p.parts[j]);
    }

    if (!media_mode) {
        llama_tokens toks;
        toks.reserve(seam_base + 4096);
        toks.assign(prev_toks.begin(), prev_toks.begin() + seam_base);
        if (!tail_p.parts.empty() && tail_p.parts[0].mark == prev.seam_mark) {
            auto t = tokenize_part_cached(vocab, q[0].text, !q[0].is_input());
            toks.insert(toks.end(), t.begin(), t.end());
            qn.push_back(t.size());
            out.n_prefix = seam_base;
        } else {
            if (seam_ntok >= 0) {
                toks.insert(toks.end(), prev_toks.begin() + seam_base, prev_toks.begin() + seam_base + seam_ntok);
                qn.push_back(seam_ntok);
                out.n_prefix = seam_base + seam_ntok;
            } else {
                auto t = tokenize_part_cached(vocab, q[0].text, !q[0].is_input());
                toks.insert(toks.end(), t.begin(), t.end());
                qn.push_back(t.size());
                out.n_prefix = seam_base;
            }
        }
        for (size_t j = 1; j < q.size(); j++) {
            auto t = tokenize_part_cached(vocab, q[j].text, !q[j].is_input());
            toks.insert(toks.end(), t.begin(), t.end());
            qn.push_back(t.size());
        }
        if (llama_vocab_get_add_eos(vocab)) {
            toks.push_back(llama_vocab_eos(vocab));
        }
        // [token-share] the whole prompt as one immutable list: the record of this response and the seat's prompt share it
        out.tokens = std::make_shared<const llama_tokens>(std::move(toks));
    } else {
        // [delta-media] the prefix keeps the previous prompt's chunks, the previous render's suffix is copied from its
        // own tokens (the text the media tokenizer adds around its chunks comes with them), and the tail is tokenized
        // with its own files, so the prompt is exactly the one a full request would tokenize
        common_chat_prompt qp;
        qp.parts = q;
        const std::string qtext = qp.str();
        if (region_start > full_s.size() || qtext.size() != full_s.size() - region_start ||
                qtext.compare(0, std::string::npos, full_s, region_start, std::string::npos) != 0) {
            out.refuse = "render_error";
            out.detail = "the re-rendered tail is not the end of the prompt";
            return out;
        }
        const size_t prev_part_len = seam_norm.size() - cut_off;
        if (prev_part_len > qtext.size() || qtext.substr(prev_part_len) != full_s.substr(hist_s.size())) {
            out.refuse = "render_error";
            out.detail = "the previous seam is not the start of the window's render";
            return out;
        }
        const std::string prev_part = qtext.substr(0, prev_part_len);
        const bool seam_is_input = prev.seam_mark != 0;
        size_t prev_end_tok = 0;
        if (prev.media != nullptr) {
            prev_end_tok = delta_media_consume_text(vocab, *prev.media, (size_t) seam_base, prev_part, marker, !seam_is_input);
            if (prev_end_tok == std::string::npos) {
                out.refuse = "render_error";
                out.detail = "the previous seam does not match the record's tokens";
                return out;
            }
        } else {
            prev_end_tok = (size_t) seam_base + tokenize_part_cached(vocab, prev_part, !seam_is_input).size();
        }
        const common_chat_prompt tail_qp = delta_prompt_range(q, prev_part_len, qtext.size());
        server_tokens tail_toks;
        try {
            tail_toks = server_media_tokenize_prompt(vocab, mctx, tail_qp, files, marker, init_opt);
        } catch (const std::exception & e) {
            out.refuse = "media_mismatch";
            out.detail = e.what();
            return out;
        }
        server_tokens dtoks;
        if (prev.media != nullptr) {
            dtoks = prev.media->clone();
            dtoks.keep_first((size_t) seam_base);
            if (!delta_tokens_append_slice(dtoks, *prev.media, (size_t) seam_base, prev_end_tok)) {
                out.refuse = "render_error";
                out.detail = "the previous seam cuts a media chunk";
                return out;
            }
        } else {
            dtoks.has_mtmd = true;
            if ((size_t) seam_base > prev_toks.size()) {
                out.refuse = "render_error";
                out.detail = "the previous seam is past the record's tokens";
                return out;
            }
            dtoks.insert(prev_toks.data(), (size_t) seam_base);
            const llama_tokens pt = tokenize_part_cached(vocab, prev_part, !seam_is_input);
            if (prev_end_tok != (size_t) seam_base + pt.size()) {
                out.refuse = "render_error";
                out.detail = "the previous seam does not match the record's tokens";
                return out;
            }
            dtoks.insert(pt.data(), pt.size());
        }
        if (!delta_tokens_append_slice(dtoks, tail_toks, 0, tail_toks.size())) {
            out.refuse = "render_error";
            out.detail = "the tail cuts a media chunk";
            return out;
        }
        if (llama_vocab_get_add_eos(vocab)) {
            dtoks.push_back(llama_vocab_eos(vocab));
        }
        const size_t region_end_tok = dtoks.size() - (llama_vocab_get_add_eos(vocab) ? 1 : 0);
        if (!delta_tokens_slice(dtoks, (size_t) seam_base, region_end_tok, qslice)) {
            out.refuse = "render_error";
            out.detail = "the seam cuts a media chunk";
            return out;
        }
        qsegs = delta_media_segments(vocab, qslice, qp, marker);
        if (qsegs.empty()) {
            out.refuse = "media_mismatch";
            out.detail = "the prompt's media markers do not match its chunks";
            return out;
        }
        have_qsegs = true;
        q_ntok = delta_media_ntok(qsegs);
        if (!server_delta_part_ntok(vocab, qp, marker, q_ntok, qn)) {
            out.refuse = "media_mismatch";
            out.detail = "the prompt's media markers do not match its chunks";
            return out;
        }
        out.tokens = dtoks.freeze();
        out.media  = std::make_shared<const server_tokens>(dtoks.clone());
        out.prompt_media = std::make_shared<const server_tokens>(dtoks.clone(/* with_data */ true));
        out.n_prefix = seam_base;
    }
    const int64_t t2 = ggml_time_us();

    // user-turn starts of the whole conversation: the history's from the previous record, the newest from the tail
    common_chat_msg_spans spans = prev.spans;
    {
        int32_t first_user = spans.first_user_message_pos();
        int32_t last_user  = spans.last_user_message_pos();
        size_t  u = std::string::npos;
        for (size_t i = tail.size(); i-- > 0; ) {
            if (delta_role(tail[i]) == "user") {
                u = i;
                break;
            }
        }
        if (u != std::string::npos) {
            try {
                common_chat_templates_inputs u_in = in;
                u_in.messages.resize(n_win + u);
                u_in.add_generation_prompt  = false;
                u_in.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
                const std::string before = delta_apply(tmpls, u_in).str();
                if (before.size() >= (media_mode ? region_start : tail_start)) {
                    // chars into q: the seam, then the tail
                    int32_t pos = seam_base;
                    if (media_mode) {
                        const size_t c = before.size() - region_start;
                        pos += have_qsegs ? delta_media_token_at(vocab, qsegs, qslice, c) : 0;
                    } else {
                        size_t  c   = seam_text.size() + (before.size() - tail_start);
                        for (size_t j = 0; j < q.size(); j++) {
                            if (c <= q[j].text.size()) {
                                pos += c == q[j].text.size() ? (int32_t) qn[j]
                                     : (int32_t) tokenize_part_cached(vocab, q[j].text.substr(0, c), !q[j].is_input()).size();
                                break;
                            }
                            c   -= q[j].text.size();
                            pos += (int32_t) qn[j];
                        }
                    }
                    last_user = pos;
                    if (first_user < 0) {
                        first_user = pos;
                    }
                }
            } catch (const std::exception &) {
                // the span is a placement hint, the prompt does not depend on it
            }
        }
        spans.spans.clear();
        if (first_user >= 0) {
            spans.add(COMMON_CHAT_ROLE_USER, first_user, 0);
        }
        if (last_user >= 0) {
            spans.add(COMMON_CHAT_ROLE_USER, last_user, 0);
        }
    }

    out.spans         = spans;
    out.t_render_ms   = (t1 - t0) / 1000.0;
    out.t_tokenize_ms = (t2 - t1) / 1000.0;

    if (!can_record) {
        return out;
    }

    auto rec = std::make_shared<server_delta_record>();
    if (cont_rec) {
        // the seam is the last message rendered whole, so the tokens before it are the record's stable part
        int32_t n_before = seam_base;
        if (media_mode) {
            const size_t c = close_at > region_start ? close_at - region_start : 0;
            n_before += have_qsegs ? delta_media_token_at(vocab, qsegs, qslice, c) : 0;
        } else {
            size_t  c        = seam_text.size() + (close_at > tail_start ? close_at - tail_start : 0);
            for (size_t j = 0; j < q.size(); j++) {
                if (c <= q[j].text.size()) {
                    n_before += c == q[j].text.size() ? (int32_t) qn[j]
                                                      : (int32_t) tokenize_part_cached(vocab, q[j].text.substr(0, c),
                                                                                       !q[j].is_input()).size();
                    break;
                }
                c        -= q[j].text.size();
                n_before += (int32_t) qn[j];
            }
        }
        rec->seam      = close_text;
        rec->seam_mark = 0;
        rec->n_seam    = -1;
        rec->single    = prev.single;
        rec->cuts.clear();
        rec->cuts.emplace_back(0, n_before);
        rec->n_stable  = n_before;
    } else {
        server_delta_media_view media_view;
        const server_delta_media_view * mv = nullptr;
        if (media_mode) {
            media_view.marker     = marker;
            media_view.marker_ntok = q_ntok;
            mv = &media_view;
        }
        if (!delta_cut_seam(vocab, prev.single, q, &qn, seam_base, gen_suffix, *rec, /* start_clean */ prev.single, mv)) {
            return out;
        }
    }
    json hist = prev.window;
    const json marked_tail = server_delta_media_to_markers(tail, marker);
    for (const auto & m : marked_tail) {
        hist.push_back(m);
    }
    auto win = server_delta_select_window(hist);
    rec->params_key = prev.params_key;
    rec->tokens     = out.tokens;
    rec->media      = out.media;
    rec->window     = std::move(win.msgs);
    rec->n_keep     = win.n_keep;
    rec->n_drop     = win.n_drop;
    rec->n_hist     = prev.n_hist + tail.size();
    rec->spans      = spans;
    rec->t_made_ms  = rec->t_used_ms = delta_now_ms();
    out.next = rec;
    return out;
}

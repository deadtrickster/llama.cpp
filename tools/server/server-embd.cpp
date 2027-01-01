#include "server-embd.h"

#include "hash/hash.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

constexpr char     EMB_MAGIC[4]   = { 'M', 'E', 'M', '1' };
constexpr uint32_t EMB_VERSION    = 1;
constexpr size_t   EMB_ALIGN      = 4096;

struct embd_header {
    char     magic[4];
    uint32_t version;
    uint64_t n_tokens;
    uint64_t n_embd;
    uint64_t ns_hash;   // the projector's identity, again in the file: the name already carries it
    char     image_id[65]; // the image's own SHA-256 hex: what a record that names it is found by
};

struct em_store {
    std::mutex mtx;
    bool       on        = false;
    std::string dir;
    std::string ns;        // 16 hex chars
    uint64_t   ns_hash   = 0;
    size_t     cap       = 0;
    size_t     hot_cap   = 0;

    // the RAM copies, most recently used first
    struct hot_entry {
        server_embd_key key;
        std::shared_ptr<const std::vector<float>> data;
    };
    std::list<hot_entry> hot;
    size_t hot_bytes = 0;
    size_t hot_peak  = 0;

    server_embd_live_fn live_fn;
    std::shared_ptr<const std::set<std::string>> ram_live;
    std::map<server_embd_key, uint32_t> pins;
    struct drop_note {
        server_embd_key key = {};
        const char *    why = nullptr;
    };
    static constexpr size_t N_DROP_NOTES = 64;
    std::array<drop_note, N_DROP_NOTES> drop_notes = {};
    size_t drop_next = 0;
    server_embd_counters st;
};

em_store & store() {
    static em_store s;
    return s;
}

std::string key_hex(const server_embd_key & key) {
    static const char * digits = "0123456789abcdef";
    std::string out(key.size() * 2, '0');
    for (size_t i = 0; i < key.size(); i++) {
        out[2 * i]     = digits[key[i] >> 4];
        out[2 * i + 1] = digits[key[i] & 0xf];
    }
    return out;
}

std::string path_of(const em_store & s, const server_embd_key & key) {
    return s.dir + "/me-" + s.ns + "-" + key_hex(key) + ".emb";
}

// the payload of one entry: the header and the rows, padded to a whole block so it can be written with O_DIRECT
std::vector<uint8_t> encode_entry(const em_store & s, const float * embd, size_t n_tokens, size_t n_embd,
                                  const std::string & image_id) {
    embd_header h;
    memcpy(h.magic, EMB_MAGIC, sizeof(h.magic));
    h.version  = EMB_VERSION;
    h.n_tokens = n_tokens;
    h.n_embd   = n_embd;
    h.ns_hash  = s.ns_hash;
    memset(h.image_id, 0, sizeof(h.image_id));
    strncpy(h.image_id, image_id.c_str(), sizeof(h.image_id) - 1);

    const size_t payload = n_tokens * n_embd * sizeof(float);
    size_t total = sizeof(h) + payload;
    total = (total + EMB_ALIGN - 1) / EMB_ALIGN * EMB_ALIGN;
    std::vector<uint8_t> buf(total, 0);
    memcpy(buf.data(), &h, sizeof(h));
    memcpy(buf.data() + sizeof(h), embd, payload);
    return buf;
}

// a block-aligned write: O_DIRECT like the records where the buffer and the size allow it, buffered otherwise
bool write_all(const std::string & path, const std::vector<uint8_t> & buf) {
    const std::string tmp = path + ".w";
#if !defined(_WIN32)
    void * mem = nullptr;
    if (posix_memalign(&mem, EMB_ALIGN, buf.size()) == 0) {
        memcpy(mem, buf.data(), buf.size());
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
        if (fd >= 0) {
            const ssize_t n = ::write(fd, mem, buf.size());
            ::close(fd);
            free(mem);
            if (n == (ssize_t) buf.size()) {
                std::error_code ec;
                std::filesystem::rename(tmp, path, ec);
                if (!ec) {
                    return true;
                }
            }
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
        free(mem);
    }
#endif
    FILE * f = fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    const size_t n = fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (n != buf.size()) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

bool read_entry(const std::string & path, const em_store & s, size_t n_tokens, size_t n_embd,
                std::vector<float> & out) {
    const size_t want = sizeof(embd_header) + n_tokens * n_embd * sizeof(float);
#if !defined(_WIN32)
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        const size_t read_size = (want + EMB_ALIGN - 1) / EMB_ALIGN * EMB_ALIGN;
        void * mem = nullptr;
        if (posix_memalign(&mem, EMB_ALIGN, read_size) == 0) {
            const ssize_t n = ::pread(fd, mem, read_size, 0);
            ::close(fd);
            if (n >= (ssize_t) want) {
                embd_header h;
                memcpy(&h, mem, sizeof(h));
                const bool ok = memcmp(h.magic, EMB_MAGIC, sizeof(h.magic)) == 0 && h.version == EMB_VERSION &&
                                h.n_tokens == n_tokens && h.n_embd == n_embd && h.ns_hash == s.ns_hash;
                if (ok) {
                    out.resize(n_tokens * n_embd);
                    memcpy(out.data(), (const uint8_t *) mem + sizeof(h), n_tokens * n_embd * sizeof(float));
                }
                free(mem);
                return ok;
            }
            free(mem);
            return false;
        }
        ::close(fd);
    }
#endif
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    std::vector<uint8_t> buf(want);
    const size_t n = fread(buf.data(), 1, want, f);
    fclose(f);
    if (n < want) {
        return false;
    }
    embd_header h;
    memcpy(&h, buf.data(), sizeof(h));
    if (memcmp(h.magic, EMB_MAGIC, sizeof(h.magic)) != 0 || h.version != EMB_VERSION || h.n_tokens != n_tokens ||
            h.n_embd != n_embd || h.ns_hash != s.ns_hash) {
        return false;
    }
    out.resize(n_tokens * n_embd);
    memcpy(out.data(), buf.data() + sizeof(h), n_tokens * n_embd * sizeof(float));
    return true;
}

struct file_row {
    std::string                   path;
    server_embd_key               key;
    std::string                   image_id;
    std::filesystem::file_time_type t;
    uint64_t                      bytes = 0;
};

// the entries on disk, oldest first, and the bytes they hold
std::vector<file_row> list_entries(const em_store & s, uint64_t & total) {
    std::vector<file_row> out;
    total = 0;
    std::error_code ec;
    const std::string prefix = "me-" + s.ns + "-";
    for (const auto & e : std::filesystem::directory_iterator(s.dir, ec)) {
        const std::string fn = e.path().filename().string();
        if (fn.rfind(prefix, 0) != 0 || fn.size() != prefix.size() + 64 + 4 || fn.compare(fn.size() - 4, 4, ".emb") != 0) {
            continue;
        }
        file_row r;
        r.path = e.path().string();
        bool ok = true;
        for (size_t i = 0; i < 32 && ok; i++) {
            for (int h = 0; h < 2; h++) {
                const char c = fn[prefix.size() + 2 * i + h];
                int v = c >= '0' && c <= '9' ? c - '0' : (c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1);
                if (v < 0) {
                    ok = false;
                    break;
                }
                r.key[i] = (uint8_t) ((r.key[i] << 4) | v);
            }
        }
        if (!ok) {
            continue;
        }
        std::error_code ec2;
        const uint64_t n = e.file_size(ec2);
        r.t = e.last_write_time(ec2);
        if (ec2) {
            continue;
        }
        // the image the entry was made from, out of its header: what an eviction has to look for in the records
        {
            FILE * f = fopen(r.path.c_str(), "rb");
            if (f != nullptr) {
                embd_header h;
                if (fread(&h, 1, sizeof(h), f) == sizeof(h) && memcmp(h.magic, EMB_MAGIC, sizeof(h.magic)) == 0) {
                    h.image_id[sizeof(h.image_id) - 1] = '\0';
                    r.image_id = h.image_id;
                }
                fclose(f);
            }
        }
        r.bytes = n;
        total += n;
        out.push_back(std::move(r));
    }
    std::sort(out.begin(), out.end(), [](const file_row & a, const file_row & b) { return a.t < b.t; });
    return out;
}

void hot_drop_locked(em_store & s, const server_embd_key & key) {
    for (auto it = s.hot.begin(); it != s.hot.end(); ++it) {
        if (it->key == key) {
            s.hot_bytes -= it->data->size() * sizeof(float);
            s.hot.erase(it);
            return;
        }
    }
}

void hot_add_locked(em_store & s, const server_embd_key & key, std::shared_ptr<const std::vector<float>> data) {
    if (s.hot_cap == 0) {
        return;
    }
    const size_t n = data->size() * sizeof(float);
    if (n > s.hot_cap) {
        return;
    }
    hot_drop_locked(s, key);
    s.hot.push_front({ key, std::move(data) });
    s.hot_bytes += n;
    while (s.hot_bytes > s.hot_cap && !s.hot.empty()) {
        s.hot_bytes -= s.hot.back().data->size() * sizeof(float);
        s.hot.pop_back();
    }
    if (s.hot_bytes > s.hot_peak) {
        s.hot_peak = s.hot_bytes;
    }
}

// [media-embd] the chunk keys the records on this tier still name, taken without the store's lock held: the reader
// reads record headers and takes its own
std::shared_ptr<const std::set<std::string>> live_keys(em_store & s) {
    server_embd_live_fn fn;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        fn = s.live_fn;
    }
    auto out = fn ? fn() : std::make_shared<const std::set<std::string>>();
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        if (s.ram_live && !s.ram_live->empty()) {
            auto merged = std::make_shared<std::set<std::string>>(*out);
            merged->insert(s.ram_live->begin(), s.ram_live->end());
            out = std::move(merged);
        }
    }
    return out;
}

// the entries a cap or a test asks to leave, oldest first; pinned keys stay and are counted, and so do the rows a
// record still names: a record outlives no image of its own, so its rows never go while it is there
std::vector<std::pair<server_embd_key, std::string>> evict_locked(em_store & s, bool force, const char * why,
                                                                  const std::set<std::string> * live = nullptr) {
    std::vector<std::pair<server_embd_key, std::string>> evicted;
    uint64_t total = 0;
    auto rows_on_disk = list_entries(s, total);
    size_t removed = 0;
    for (const auto & r : rows_on_disk) {
        if (!force && total <= s.cap) {
            break;
        }
        if (s.pins.find(r.key) != s.pins.end()) {
            s.st.pin_skips++;
            continue;
        }
        if (!force && live != nullptr && live->find(key_hex(r.key)) != live->end()) {
            s.st.pin_skips++;
            continue;
        }
        std::error_code ec;
        if (!std::filesystem::remove(r.path, ec)) {
            continue;
        }
        total -= r.bytes;
        removed++;
        s.st.evicted++;
        s.drop_notes[s.drop_next % em_store::N_DROP_NOTES] = { r.key, why };
        s.drop_next++;
        evicted.emplace_back(r.key, r.image_id);
        hot_drop_locked(s, r.key);
    }
    s.st.bytes     = total;
    s.st.n_entries = rows_on_disk.size() - removed;
    return evicted;
}

void embd_unpin(const server_embd_key & key) {
    em_store & s = store();
    std::vector<std::pair<server_embd_key, std::string>> evicted;
    uint64_t total = 0;
    size_t   cap   = 0;
    auto live = live_keys(s);
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        if (!s.on) {
            return;
        }
        auto it = s.pins.find(key);
        if (it != s.pins.end() && --it->second == 0) {
            s.pins.erase(it);
        }
        s.st.pinned = s.pins.size();
        evicted = evict_locked(s, false, "the disk cap after a pin let go", live.get());
        total   = s.st.bytes;
        cap     = s.cap;
    }
    if (!evicted.empty()) {
        LOG_INF("srv  %12.*s: [media-embd] evicted %zu entr%s, %.1f MiB left of a %.1f MiB cap\n", 12, __func__,
                evicted.size(), evicted.size() == 1 ? "y" : "ies", total / 1048576.0, cap / 1048576.0);
    }
}

struct embd_pin_handle {
    server_embd_key key;
    ~embd_pin_handle() { embd_unpin(key); }
};

} // namespace

void server_embd_init(const std::string & dir, const std::string & ns, size_t disk_bytes, size_t hot_bytes) {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.dir     = dir;
    s.ns      = ns;
    s.ns_hash = 0xcbf29ce484222325ull;
    for (char c : ns) {
        s.ns_hash = (s.ns_hash ^ (uint8_t) c) * 0x100000001b3ull;
    }
    s.cap     = disk_bytes;
    s.hot_cap = hot_bytes;
    s.on       = !dir.empty() && disk_bytes > 0 && !ns.empty();
    s.st       = server_embd_counters();
    s.st.cap   = s.on ? disk_bytes : 0;
    s.st.hot_cap = s.on ? hot_bytes : 0;
    s.hot.clear();
    s.hot_bytes = 0;
    s.hot_peak  = 0;
    s.pins.clear();
    s.drop_notes = {};
    s.drop_next  = 0;
    if (!s.on) {
        return;
    }
    uint64_t total = 0;
    const auto rows = list_entries(s, total);
    s.st.bytes     = total;
    s.st.n_entries = rows.size();
}

bool server_embd_enabled() {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    return s.on;
}

server_embd_key server_embd_key_of(const server_embd_key & chunk_key) {
    em_store & s = store();
    server_embd_key out = {};
    std::lock_guard<std::mutex> lk(s.mtx);
    if (!s.on) {
        return out;
    }
    std::string buf;
    buf.append((const char *) chunk_key.data(), chunk_key.size());
    buf.append((const char *) &s.ns_hash, sizeof(s.ns_hash));
    buf.append(s.ns);
    const std::array<uint8_t, 32> h = hash_sha256(buf.data(), buf.size());
    memcpy(out.data(), h.data(), out.size());
    return out;
}

void server_embd_set_live_cb(server_embd_live_fn fn) {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.live_fn = std::move(fn);
}

void server_embd_set_ram_live(std::shared_ptr<const std::set<std::string>> keys) {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.ram_live = std::move(keys);
}

// [media-embd] a record that went takes its rows with it: every row no record on the tier names is dropped here
size_t server_embd_drop_unreferenced() {
    em_store & s = store();
    if (!s.on) {
        return 0;
    }
    auto live = live_keys(s);
    size_t removed = 0;
    uint64_t total = 0;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        auto rows_on_disk = list_entries(s, total);
        for (const auto & r : rows_on_disk) {
            if (live->find(key_hex(r.key)) != live->end() || s.pins.find(r.key) != s.pins.end()) {
                continue;
            }
            std::error_code ec;
            if (!std::filesystem::remove(r.path, ec)) {
                continue;
            }
            total -= r.bytes;
            removed++;
            s.st.evicted++;
            s.drop_notes[s.drop_next % em_store::N_DROP_NOTES] = { r.key, "no record names it any more" };
            s.drop_next++;
            hot_drop_locked(s, r.key);
        }
        s.st.bytes     = total;
        s.st.n_entries = rows_on_disk.size() - removed;
    }
    if (removed > 0) {
        LOG_INF("srv  %12.*s: [media-embd] dropped %zu row%s no record names any more, %.1f MiB left\n", 12, __func__,
                removed, removed == 1 ? "" : "s", total / 1048576.0);
    }
    return removed;
}

bool server_embd_has(const server_embd_key & key) {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    if (!s.on) {
        return false;
    }
    for (const auto & h : s.hot) {
        if (h.key == key) {
            return true;
        }
    }
    std::error_code ec;
    return std::filesystem::exists(path_of(s, key), ec);
}

std::shared_ptr<void> server_embd_pin(const server_embd_key & key) {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    if (!s.on) {
        return nullptr;
    }
    bool has = false;
    for (const auto & h : s.hot) {
        if (h.key == key) {
            has = true;
            break;
        }
    }
    if (!has) {
        std::error_code ec;
        has = std::filesystem::exists(path_of(s, key), ec);
    }
    if (!has) {
        return nullptr;
    }
    s.pins[key]++;
    s.st.pins++;
    s.st.pinned = s.pins.size();
    return std::shared_ptr<embd_pin_handle>(new embd_pin_handle{ key });
}

std::string server_embd_last_drop(const server_embd_key & key) {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    for (const auto & n : s.drop_notes) {
        if (n.why != nullptr && n.key == key) {
            return n.why;
        }
    }
    return "";
}

size_t server_embd_test_evict_unpinned() {
    em_store & s = store();
    std::vector<std::pair<server_embd_key, std::string>> evicted;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        if (!s.on) {
            return 0;
        }
        // a test hook: a zero cap, so the rows a record names go too
        evicted = evict_locked(s, true, "the test eviction between admission and prefill");
    }
    return evicted.size();
}

bool server_embd_put(const server_embd_key & key, const float * embd, size_t n_tokens, size_t n_embd,
                     const std::string & image_id) {
    em_store & s = store();
    if (embd == nullptr || n_tokens == 0 || n_embd == 0) {
        return false;
    }
    std::unique_lock<std::mutex> lk(s.mtx);
    if (!s.on) {
        return false;
    }
    const uint64_t entry = sizeof(embd_header) + n_tokens * n_embd * sizeof(float);
    if (entry > s.cap) {
        s.st.failed++;
        return false;
    }
    const std::string path = path_of(s, key);
    // [wear] the rows of an image are written once: an entry this box already holds is not written again
    const uint64_t padded = (entry + EMB_ALIGN - 1) / EMB_ALIGN * EMB_ALIGN;
    std::error_code ec;
    if (std::filesystem::file_size(path, ec) == padded && !ec) {
        return true;
    }
    const bool written = write_all(path, encode_entry(s, embd, n_tokens, n_embd, image_id));
    if (!written) {
        s.st.failed++;
        LOG_WRN("srv  %12.*s: [media-embd] %zu x %zu rows could not be written to %s\n", 12, __func__, n_tokens,
                n_embd, path.c_str());
        return false;
    }
    s.st.puts++;
    std::vector<float> rows(embd, embd + n_tokens * n_embd);
    hot_add_locked(s, key, std::make_shared<const std::vector<float>>(std::move(rows)));
    lk.unlock();
    // the cap, over the rows no record names: the live set is taken outside the lock, the reader reads the disk
    {
        // the rows just written belong to the prompt that is being prefilled: they stay, and so does every row a
        // record names
        auto live   = live_keys(s);
        auto guarded = std::make_shared<std::set<std::string>>(live ? *live : std::set<std::string>{});
        guarded->insert(key_hex(key));
        std::unique_lock<std::mutex> lk2(s.mtx);
        auto evicted = evict_locked(s, false, "the disk cap on a tower write", guarded.get());
        const uint64_t total = s.st.bytes;
        const size_t   cap   = s.cap;
        lk2.unlock();
        if (!evicted.empty()) {
            LOG_INF("srv  %12.*s: [media-embd] evicted %zu entr%s, %.1f MiB left of a %.1f MiB cap\n", 12, __func__,
                    evicted.size(), evicted.size() == 1 ? "y" : "ies", total / 1048576.0, cap / 1048576.0);
        }
    }
    return true;
}

bool server_embd_get(const server_embd_key & key, size_t n_tokens, size_t n_embd, std::vector<float> & out) {
    em_store & s = store();
    std::unique_lock<std::mutex> lk(s.mtx);
    if (!s.on) {
        return false;
    }
    s.st.gets++;
    for (const auto & h : s.hot) {
        if (h.key == key) {
            if (h.data->size() != n_tokens * n_embd) {
                s.st.misses++;
                return false;
            }
            out = *h.data;
            s.st.hits++;
            return true;
        }
    }
    const std::string path = path_of(s, key);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        s.st.misses++;
        return false;
    }
    if (!read_entry(path, s, n_tokens, n_embd, out)) {
        s.st.misses++;
        LOG_WRN("srv  %12.*s: [media-embd] %s does not read back as %zu x %zu rows\n", 12, __func__, path.c_str(),
                n_tokens, n_embd);
        return false;
    }
    s.st.hits++;
    hot_add_locked(s, key, std::make_shared<const std::vector<float>>(out));
    return true;
}

std::string server_embd_key_hex(const server_embd_key & chunk_key) {
    return key_hex(chunk_key);
}

std::string server_embd_store_key_hex(const server_embd_key & chunk_key) {
    const server_embd_key key = server_embd_key_of(chunk_key);
    return key == server_embd_key{} ? std::string() : key_hex(key);
}

bool server_embd_key_from_hex(const std::string & hex, server_embd_key & chunk_key) {
    if (hex.size() != chunk_key.size() * 2) {
        return false;
    }
    const auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < chunk_key.size(); i++) {
        const int hi = nib(hex[2 * i]);
        const int lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        chunk_key[i] = (uint8_t) ((hi << 4) | lo);
    }
    return true;
}

std::string server_embd_entry_name(const server_embd_key & chunk_key) {
    const server_embd_key key = server_embd_key_of(chunk_key);
    if (key == server_embd_key{}) {
        return std::string();
    }
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    if (!s.on) {
        return std::string();
    }
    return std::filesystem::path(path_of(s, key)).filename().string();
}

// [media-embd] the entry this box holds for a chunk, as the file it keeps it in, for a peer that has no rows of its
// own: false when this box has none
bool server_embd_export(const server_embd_key & chunk_key, std::vector<uint8_t> & out) {
    const server_embd_key key = server_embd_key_of(chunk_key);
    if (key == server_embd_key{}) {
        return false;
    }
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    if (!s.on) {
        return false;
    }
    const std::string path = path_of(s, key);
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || size <= sizeof(embd_header) || size > s.cap) {
        return false;
    }
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    out.resize(size);
    const size_t n = fread(out.data(), 1, size, f);
    fclose(f);
    if (n != size) {
        return false;
    }
    embd_header h;
    memcpy(&h, out.data(), sizeof(h));
    if (memcmp(h.magic, EMB_MAGIC, sizeof(h.magic)) != 0 || h.version != EMB_VERSION || h.ns_hash != s.ns_hash) {
        return false;
    }
    return true;
}

// [media-embd] the rows another box's tower made for the same image, stored here under this box's identity: the
// entry carries that box's projector identity in its header and the rows are the same floats
bool server_embd_import(const server_embd_key & chunk_key, const uint8_t * entry, size_t n) {
    if (entry == nullptr || n < sizeof(embd_header)) {
        return false;
    }
    embd_header h;
    memcpy(&h, entry, sizeof(h));
    if (memcmp(h.magic, EMB_MAGIC, sizeof(h.magic)) != 0 || h.version != EMB_VERSION || h.n_tokens == 0 ||
            h.n_embd == 0) {
        return false;
    }
    const size_t payload = (size_t) h.n_tokens * (size_t) h.n_embd * sizeof(float);
    if (payload / sizeof(float) / (size_t) h.n_tokens != (size_t) h.n_embd || n < sizeof(h) + payload) {
        return false;
    }
    const server_embd_key key = server_embd_key_of(chunk_key);
    if (key == server_embd_key{}) {
        return false;
    }
    h.image_id[sizeof(h.image_id) - 1] = 0;
    return server_embd_put(key, (const float *) (entry + sizeof(h)), (size_t) h.n_tokens, (size_t) h.n_embd,
                           std::string(h.image_id));
}

server_embd_counters server_embd_get_counters() {
    em_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    server_embd_counters st = s.st;
    st.hot_bytes   = s.hot_bytes;
    st.hot_peak    = s.hot_peak;
    st.hot_entries = s.hot.size();
    st.pinned      = s.pins.size();
    return st;
}

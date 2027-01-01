#include "server-media.h"

#include "hash/hash.h"
#include "log.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>

namespace {

struct media_entry {
    bool             used  = false;
    bool             file  = false;
    server_media_key key   = {};
    size_t           bytes = 0;
    uint64_t         gen   = 0;
    std::weak_ptr<const mtmd_input_chunk>     chunk;
    std::weak_ptr<const std::vector<uint8_t>> data;
};

struct media_store {
    std::mutex              mtx;
    std::condition_variable cv;
    std::vector<media_entry> entries;  // sized once, at init
    size_t   cap      = 0;
    size_t   held     = 0;
    size_t   reserved = 0;
    size_t   files    = 0;             // of held + reserved, the files'
    uint32_t n_used   = 0;             // entries in use or reserved
    uint64_t next_gen = 1;
    uint64_t next_ticket = 0;
    std::deque<uint64_t> waiting;      // blocking reservations, served in arrival order
    std::function<void()> wake;
    struct drop_note {
        server_media_key key = {};
        const char *     why = nullptr;
    };
    static constexpr size_t N_DROP_NOTES = 64;
    std::array<drop_note, N_DROP_NOTES> drop_notes = {};
    size_t drop_next = 0;
    server_media_stats st;

    bool enabled() const { return !entries.empty(); }

    bool fits_locked(size_t bytes, uint32_t slots, bool for_files) const {
        return held + reserved + bytes <= cap && n_used + slots <= entries.size() &&
               (!for_files || files + bytes <= cap / 2);
    }

    void take_locked(server_media_reservation & r, size_t bytes, uint32_t slots) {
        reserved += bytes;
        n_used   += slots;
        files    += r.files ? bytes : 0;
        r.bytes  += bytes;
        r.slots  += slots;
        st.peak   = std::max(st.peak, held + reserved);
    }

    // the entry `idx` of generation `gen` is gone: its bytes and its place are free
    void drop(size_t idx, uint64_t gen) {
        std::function<void()> fn;
        {
            std::lock_guard<std::mutex> lk(mtx);
            media_entry & e = entries[idx];
            if (!e.used || e.gen != gen) {
                return;
            }
            held  -= e.bytes;
            files -= e.file ? e.bytes : 0;
            n_used--;
            drop_notes[drop_next % N_DROP_NOTES] = { e.key, "the last reference let go (a prompt in the KV or a task)" };
            drop_next++;
            e = media_entry();
            fn = wake;
        }
        cv.notify_all();
        if (fn) {
            fn();
        }
    }

    // a free entry for a new chunk or file, out of `r`; -1 when r is short and there is no room now
    int place_locked(server_media_reservation & r, size_t bytes) {
        if (r.slots == 0 || r.bytes < bytes) {
            const size_t   more_b = r.bytes < bytes ? bytes - r.bytes : 0;
            const uint32_t more_s = r.slots == 0 ? 1 : 0;
            if (!fits_locked(more_b, more_s, r.files)) {
                return -1;
            }
            take_locked(r, more_b, more_s);
        }
        for (size_t i = 0; i < entries.size(); i++) {
            if (!entries[i].used) {
                r.bytes  -= bytes;
                r.slots  -= 1;
                reserved -= bytes;
                held     += bytes;
                entries[i].used  = true;
                entries[i].bytes = bytes;
                entries[i].gen   = next_gen++;
                return (int) i;
            }
        }
        GGML_ABORT("media store: no free entry although one was reserved");
    }
};

media_store & store() {
    static media_store s;
    return s;
}

thread_local const std::function<bool()> * t_closed = nullptr;

} // namespace

void server_media_reservation::release() {
    if (bytes == 0 && slots == 0) {
        return;
    }
    media_store & s = store();
    std::function<void()> fn;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        s.reserved -= bytes;
        s.n_used   -= slots;
        s.files    -= files ? bytes : 0;
        fn = s.wake;
    }
    bytes = 0;
    slots = 0;
    s.cv.notify_all();
    if (fn) {
        fn();
    }
}

void server_media_init(uint32_t n_slots, size_t cap_bytes) {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    GGML_ASSERT(s.n_used == 0 && "the media store is sized once, before any request");
    s.entries.assign(n_slots, media_entry());
    s.cap        = n_slots > 0 ? cap_bytes : 0;
    s.st         = server_media_stats();
    s.drop_notes = {};
    s.drop_next  = 0;
    s.st.cap     = s.cap;
    s.st.n_slots = n_slots;
}

bool server_media_enabled() {
    return store().enabled();
}

size_t server_media_cap() {
    return store().cap;
}

server_media_status server_media_reserve(server_media_reservation & r, size_t bytes, uint32_t slots, bool wait) {
    media_store & s = store();
    std::unique_lock<std::mutex> lk(s.mtx);
    // files take at most half the store, so the other half is always there to decode into once the data of the
    // prompts that wait for a seat is let go: a decode larger than that half would wait forever
    if (bytes > s.cap / 2 || slots > s.entries.size()) {
        s.st.too_big++;
        return SERVER_MEDIA_TOO_BIG;
    }
    if (!wait) {
        if (!s.fits_locked(bytes, slots, r.files)) {
            s.st.not_now++;
            return SERVER_MEDIA_NOT_NOW;
        }
        s.take_locked(r, bytes, slots);
        return SERVER_MEDIA_OK;
    }
    if (s.waiting.empty() && s.fits_locked(bytes, slots, r.files)) {
        s.take_locked(r, bytes, slots);
        return SERVER_MEDIA_OK;
    }
    // in line behind the requests that came first, so a large one is not passed forever by small ones
    const uint64_t ticket = s.next_ticket++;
    s.waiting.push_back(ticket);
    s.st.waits++;
    const auto t0 = std::chrono::steady_clock::now();
    const std::function<bool()> * closed = t_closed;
    server_media_status res = SERVER_MEDIA_OK;
    while (!(s.waiting.front() == ticket && s.fits_locked(bytes, slots, r.files))) {
        s.cv.wait_for(lk, std::chrono::milliseconds(250));
        if (closed != nullptr && *closed) {
            lk.unlock();
            const bool gone = (*closed)();
            lk.lock();
            if (gone) {
                res = SERVER_MEDIA_GONE;
                break;
            }
        }
    }
    for (auto it = s.waiting.begin(); it != s.waiting.end(); ++it) {
        if (*it == ticket) {
            s.waiting.erase(it);
            break;
        }
    }
    if (res == SERVER_MEDIA_OK) {
        s.take_locked(r, bytes, slots);
    }
    s.st.wait_ms += (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    lk.unlock();
    s.cv.notify_all();
    return res;
}

server_media_chunk server_media_find(const server_media_key & key) {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    for (const auto & e : s.entries) {
        if (e.used && !e.file && e.key == key) {
            if (auto p = e.chunk.lock()) {
                s.st.hits++;
                return p;
            }
        }
    }
    return nullptr;
}

std::string server_media_last_drop(const server_media_key & key) {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    for (const auto & n : s.drop_notes) {
        if (n.why != nullptr && n.key == key) {
            return n.why;
        }
    }
    return "";
}

server_media_file server_media_find_file(const server_media_key & key) {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    for (const auto & e : s.entries) {
        if (e.used && e.file && e.key == key) {
            if (auto p = e.data.lock()) {
                return p;
            }
        }
    }
    return nullptr;
}

server_media_chunk server_media_intern(const server_media_key & key, mtmd_input_chunk * chunk, server_media_reservation & r) {
    media_store & s = store();
    if (!s.enabled()) {
        return server_media_chunk(chunk, mtmd_input_chunk_free);
    }
    const size_t bytes = mtmd_input_chunk_get_payload_bytes(chunk);
    std::unique_lock<std::mutex> lk(s.mtx);
    for (const auto & e : s.entries) {
        if (e.used && !e.file && e.key == key) {
            if (auto p = e.chunk.lock()) {
                lk.unlock();
                mtmd_input_chunk_free(chunk);
                return p;
            }
        }
    }
    const int idx = s.place_locked(r, bytes);
    if (idx < 0) {
        lk.unlock();
        mtmd_input_chunk_free(chunk);
        return nullptr;
    }
    const uint64_t gen = s.entries[idx].gen;
    server_media_chunk p(chunk, [idx, gen](const mtmd_input_chunk * c) {
        mtmd_input_chunk_free(const_cast<mtmd_input_chunk *>(c));
        store().drop((size_t) idx, gen);
    });
    s.entries[idx].key   = key;
    s.entries[idx].chunk = p;
    return p;
}

server_media_chunk server_media_adopt(const server_media_key & key, server_media_chunk && chunk, server_media_reservation & r) {
    media_store & s = store();
    if (!s.enabled()) {
        return std::move(chunk);
    }
    const size_t bytes = mtmd_input_chunk_get_payload_bytes(chunk.get());
    std::unique_lock<std::mutex> lk(s.mtx);
    for (const auto & e : s.entries) {
        if (e.used && !e.file && e.key == key) {
            if (auto p = e.chunk.lock()) {
                lk.unlock();
                chunk.reset();
                return p;
            }
        }
    }
    const int idx = s.place_locked(r, bytes);
    if (idx < 0) {
        return nullptr;
    }
    const uint64_t gen = s.entries[idx].gen;
    const mtmd_input_chunk * raw = chunk.get();
    server_media_chunk p(raw, [owner = std::move(chunk), idx, gen](const mtmd_input_chunk *) mutable {
        owner.reset();
        store().drop((size_t) idx, gen);
    });
    s.entries[idx].key   = key;
    s.entries[idx].chunk = p;
    return p;
}

server_media_file server_media_intern_file(const server_media_key & key, std::vector<uint8_t> && bytes, server_media_reservation & r) {
    media_store & s = store();
    std::unique_lock<std::mutex> lk(s.mtx);
    for (const auto & e : s.entries) {
        if (e.used && e.file && e.key == key) {
            if (auto p = e.data.lock()) {
                return p;
            }
        }
    }
    const int idx = s.place_locked(r, bytes.size());
    if (idx < 0) {
        return nullptr;
    }
    const uint64_t gen = s.entries[idx].gen;
    server_media_file p(new std::vector<uint8_t>(std::move(bytes)), [idx, gen](const std::vector<uint8_t> * v) {
        delete v;
        store().drop((size_t) idx, gen);
    });
    s.entries[idx].file = true;
    s.entries[idx].key  = key;
    s.entries[idx].data = p;
    return p;
}

server_media_key server_media_chunk_key(const mtmd_input_chunk * chunk, uint32_t part) {
    // the saved form is the metadata only: the id, the token layout and the size of every entry
    size_t n = 0;
    std::vector<char> buf;
    if (mtmd_input_chunk_save(chunk, nullptr, 0, &n) == 0) {
        buf.resize(n + sizeof(part));
        if (mtmd_input_chunk_save(chunk, buf.data(), n, &n) != 0) {
            buf.clear();
        }
    }
    if (buf.empty()) {
        // unreachable for a chunk mtmd made; a key no other chunk has keeps it out of the store's sharing
        static std::atomic<uint64_t> unique{0};
        const uint64_t u = unique.fetch_add(1);
        buf.resize(sizeof(u) + sizeof(part));
        memcpy(buf.data(), &u, sizeof(u));
        n = sizeof(u);
    }
    memcpy(buf.data() + n, &part, sizeof(part));
    return hash_sha256(buf.data(), buf.size());
}

void server_media_set_wake(std::function<void()> fn) {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.wake = std::move(fn);
}

void server_media_set_closed(const std::function<bool()> * fn) {
    t_closed = fn;
}

void server_media_note_lazy() {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.st.lazy++;
}

void server_media_note_dropped(uint64_t n) {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.st.dropped += n;
}

void server_media_note_decode() {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.st.decodes++;
}

void server_media_note_hit() {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.st.hits++;
}

void server_media_note_tower(bool reencode) {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.st.tower_runs++;
    if (reencode) {
        s.st.tower_reencodes++;
    }
}

server_media_stats server_media_get_stats() {
    media_store & s = store();
    std::lock_guard<std::mutex> lk(s.mtx);
    server_media_stats out = s.st;
    out.bytes    = s.held;
    out.reserved = s.reserved;
    out.n_used   = s.n_used;
    return out;
}

#pragma once

#include "mtmd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

// [media-store] One store for the decoded media of every prompt in the server. A prompt holds references into it,
// never copies. Its size is fixed at startup: a table of entries and a byte cap, the chunk count times the largest
// chunk the projector makes. Bytes are reserved before anything is decoded, so the data held never passes the cap;
// a request that does not fit waits for references to drop.

using server_media_key   = std::array<uint8_t, 32>;
using server_media_chunk = std::shared_ptr<const mtmd_input_chunk>;
using server_media_file  = std::shared_ptr<const std::vector<uint8_t>>;

enum server_media_status {
    SERVER_MEDIA_OK,
    SERVER_MEDIA_NOT_NOW,  // no room now, retry when references drop
    SERVER_MEDIA_TOO_BIG,  // more than the whole store
    SERVER_MEDIA_GONE,     // the client went away while waiting
};

struct server_media_stats {
    size_t   cap      = 0;
    size_t   bytes    = 0;   // held by entries
    size_t   reserved = 0;   // reserved for decodes in flight
    size_t   peak     = 0;   // the most held plus reserved at once
    uint32_t n_slots  = 0;
    uint32_t n_used   = 0;
    uint64_t hits     = 0;   // chunks found in the store instead of decoded
    uint64_t decodes  = 0;   // files decoded
    uint64_t waits    = 0;   // reservations that had to wait
    uint64_t wait_ms  = 0;
    uint64_t not_now  = 0;   // non-blocking reservations refused
    uint64_t too_big  = 0;
    uint64_t lazy     = 0;   // prompts sent on without their data, decoded at prefill
    uint64_t dropped  = 0;   // chunk data let go by a prompt once in the KV
    uint64_t tower_runs     = 0;   // image chunks the vision tower encoded
    uint64_t tower_reencodes = 0;  // of those, images this server had encoded before: a second tower run
};

// bytes and entries held for a decode in flight; what an interned entry does not take goes back on destruction
struct server_media_reservation {
    size_t   bytes = 0;
    uint32_t slots = 0;
    bool     files = false;  // for files: they may take at most half the store, the rest is room to decode into

    server_media_reservation() = default;
    server_media_reservation(const server_media_reservation &) = delete;
    server_media_reservation & operator=(const server_media_reservation &) = delete;
    ~server_media_reservation() { release(); }

    void release();
};

// n_slots == 0 turns the store off: chunks are shared between prompts but nothing is counted or capped
void   server_media_init(uint32_t n_slots, size_t cap_bytes);
bool   server_media_enabled();
size_t server_media_cap();

// adds to `r`; wait = false answers NOT_NOW at once. A prompt holds its files for its whole life, to decode a
// chunk again after its data was let go, so files are held to half the store: a seated prompt always has room to
// decode into once the prompts that wait for a seat let go of their data
server_media_status server_media_reserve(server_media_reservation & r, size_t bytes, uint32_t slots, bool wait);

// a live chunk with this key, or nullptr
server_media_chunk server_media_find(const server_media_key & key);

// why a key left the store, for the log of a chunk that later has no bytes; empty when it was never dropped
std::string server_media_last_drop(const server_media_key & key);

// a live file with this SHA-256, or nullptr
server_media_file server_media_find_file(const server_media_key & key);

// takes `chunk`. A live chunk with the same key is returned instead and `chunk` is freed; otherwise the new entry
// takes its bytes and one entry out of `r`. nullptr when `r` is short and no room is left now
server_media_chunk server_media_intern(const server_media_key & key, mtmd_input_chunk * chunk, server_media_reservation & r);

// the same for a chunk this prompt already owns alone: the store takes over `chunk`'s ownership
server_media_chunk server_media_adopt(const server_media_key & key, server_media_chunk && chunk, server_media_reservation & r);

// the file bytes, by their SHA-256: an existing entry, or a new one taken out of `r`
server_media_file server_media_intern_file(const server_media_key & key, std::vector<uint8_t> && bytes, server_media_reservation & r);

// the key of a chunk: its metadata (the id is the SHA-256 of the file) and which chunk of the file it is
server_media_key server_media_chunk_key(const mtmd_input_chunk * chunk, uint32_t part);

// called after references drop, from any thread: wakes a loop that waits for room
void server_media_set_wake(std::function<void()> fn);

// the waiting request's "client gone" check, for this thread; nullptr clears it
void server_media_set_closed(const std::function<bool()> * fn);

void server_media_note_lazy();
void server_media_note_dropped(uint64_t n);
void server_media_note_decode();
void server_media_note_hit();
// an image chunk the tower encoded: `reencode` when the image was encoded before (a restore landed before it, or a
// parked prefill resumed below it)
void server_media_note_tower(bool reencode);

server_media_stats server_media_get_stats();

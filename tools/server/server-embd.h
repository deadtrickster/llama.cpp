#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

// [media-embd] the vision tower's output for an image chunk: the rows it produced, as fed to the model. They are
// keyed by the chunk's own key - its metadata, which holds the image's SHA-256 and the slice it is - under the
// identity of the projector that made them, so another mmproj is another entry. The rows are written the first
// time a chunk is encoded and read back when a later prompt needs the same image and has no bytes for it: a
// resumed prefill, a delta record's placeholder. The tower then runs once per image, whatever happens to the
// bytes. On disk beside the cache tier (one file an entry, O_DIRECT), the most used also in RAM, both capped.

using server_embd_key = std::array<uint8_t, 32>;

// dir: the cache directory the entries live in; ns: the projector's identity; disk_bytes: the cap of all entries
// on disk; hot_bytes: the cap of their RAM copies. A dir empty or a disk cap of 0 leaves the store off
void server_embd_init(const std::string & dir, const std::string & ns, size_t disk_bytes, size_t hot_bytes);
bool server_embd_enabled();

// the store's key of a chunk: its key under this projector's identity
server_embd_key server_embd_key_of(const server_embd_key & chunk_key);

bool server_embd_has(const server_embd_key & key);
// [media-pin] holds the entry for a key: while the handle lives an eviction for the disk cap skips it. Null when
// the store is off or the key has no entry now
std::shared_ptr<void> server_embd_pin(const server_embd_key & key);
// why a key left the store, for the log of a chunk that later has no rows; empty when it was never evicted
std::string server_embd_last_drop(const server_embd_key & key);
// test only: evict every entry no pin holds, as a zero cap would, and return how many were removed
size_t server_embd_test_evict_unpinned();
// false: not stored (the store is off, the entry is larger than the cap, or the write failed)
// `image_id`: the image's own SHA-256 hex, kept in the entry so an eviction can find the records that name it
bool server_embd_put(const server_embd_key & key, const float * embd, size_t n_tokens, size_t n_embd,
                     const std::string & image_id);
bool server_embd_get(const server_embd_key & key, size_t n_tokens, size_t n_embd, std::vector<float> & out);

// [media-embd] a chunk's own key as a peer names its rows by: 64 hex digits, not this box's store key
std::string server_embd_key_hex(const server_embd_key & chunk_key);
// [media-embd] the hex the store's own file name carries for a chunk's rows: what the live set is compared against
std::string server_embd_store_key_hex(const server_embd_key & chunk_key);
bool        server_embd_key_from_hex(const std::string & hex, server_embd_key & chunk_key);
// [media-embd] the file this box keeps a chunk's rows in, named so a peer that serves the tier directory serves them
// beside the records; empty when the store is off
std::string server_embd_entry_name(const server_embd_key & chunk_key);
// [media-embd] the entry this box holds for a chunk, as the file it keeps it in, for a peer that has no rows of its
// own; false when this box has none
bool server_embd_export(const server_embd_key & chunk_key, std::vector<uint8_t> & out);
// [media-embd] the rows another box's tower made for the same image, stored here under this box's identity: the
// entry carries that box's projector identity in its header and the rows are the same floats
bool server_embd_import(const server_embd_key & chunk_key, const uint8_t * entry, size_t n);

// [media-embd] the chunk keys the records on this tier still name, as the server reads them off its records: a row a
// record names is not evicted, whatever the disk cap says, and a row no record names is nobody's
using server_embd_live_fn = std::function<std::shared_ptr<const std::set<std::string>>()>;
void server_embd_set_live_cb(server_embd_live_fn fn);
// [media-embd] the keys the entries held in RAM name, published by the server thread: an entry not yet on the disk
// keeps its rows alive too
void server_embd_set_ram_live(std::shared_ptr<const std::set<std::string>> keys);
// [media-embd] drop every row no live record names: a record that went takes its rows with it. Returns how many
size_t server_embd_drop_unreferenced();

struct server_embd_counters {
    uint64_t puts           = 0;
    uint64_t gets           = 0;
    uint64_t hits           = 0;
    uint64_t misses         = 0;
    uint64_t evicted        = 0;
    uint64_t evicted_records = 0;
    uint64_t pins           = 0;  // pin handles taken
    uint64_t pin_skips      = 0;  // evictions skipped because a pin holds the entry
    uint64_t pinned         = 0;  // entries pinned now
    uint64_t failed         = 0;
    uint64_t bytes          = 0;  // entries on disk
    uint64_t n_entries      = 0;
    uint64_t cap            = 0;
    uint64_t hot_bytes      = 0;
    uint64_t hot_peak       = 0;
    uint64_t hot_entries    = 0;
    uint64_t hot_cap        = 0;
};
server_embd_counters server_embd_get_counters();

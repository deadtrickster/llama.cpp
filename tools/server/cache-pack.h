#pragma once

#include "llama.h" // llama_pos

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

//
// [cache-pack] content-addressed KV row groups in append-only packs
//
// phase 4 of docs/cache-tier-plan.md. a group is the rows one sequence's state holds for one window of absolute
// positions - the bytes llama_state_seq_get_data_span() writes, which carry every row's position and no seat
// identity. a conversation is then a list of (window, hash) pairs, and two conversations that share a prefix
// share the groups of that prefix: one copy on disk, which is the thing write-through cannot do today (each
// snapshot rewrites the whole state, so a 100k-token conversation costs ~12.7x its own size in writes).
//
// three properties the design rests on, and what each one costs:
//
//   - append-only. a group is written once at the end of a pack and never rewritten in place, so a crash costs a
//     torn journal tail and not a corrupt middle. nothing here needs a lock across a read
//   - content-addressed. a group's identity is its key (model, window) *and* the hash of its bytes. the same
//     window with different KV is a different group, which is why a key can hold more than one entry
//   - reclaim by punching. when the last record referencing a group goes, its range is punched out of the pack
//     (FALLOC_FL_PUNCH_HOLE) and the file keeps its apparent size. the pack is the unit of the file, the group
//     is the unit of the hole, and 4 KiB alignment is what makes the two not interfere
//
// what is deliberately not here: the store does not know what a KV row is, does not parse the span stream, and
// does not decide when to write. the section order is the library's business (see llama_memory_i::state_write_span),
// so a group is one span blob for one window and the store never splits it. refcounts are the caller's too: a
// restart that has indexed no records yet must not punch a conversation it has not read.
//

// which window of which model a group covers. the window length is part of the identity on purpose: a store
// that changed --cache-group-tokens would otherwise read a 128-token group as the first half of a 256-token one
struct cache_group_key {
    std::string model_key;  // the same fingerprint the spill files carry, so one directory can hold several models
    llama_pos   pos_lo   = 0;
    int32_t     n_window = 0;

    bool operator==(const cache_group_key & other) const {
        return pos_lo   == other.pos_lo
            && n_window == other.n_window
            && model_key == other.model_key;
    }

    bool operator<(const cache_group_key & other) const {
        if (pos_lo != other.pos_lo) {
            return pos_lo < other.pos_lo;
        }

        if (n_window != other.n_window) {
            return n_window < other.n_window;
        }

        return model_key < other.model_key;
    }

    std::string to_string() const;
};

// a group's identity: the window, and the bytes that were written into it. a record reuses a group only when the
// key and the hash both match - the key alone would let a rewritten window be read as the old one, and the hash
// alone would let a group from another window be read at this one's positions
struct cache_group_id {
    cache_group_key key;
    uint64_t        hash_hi = 0;
    uint64_t        hash_lo = 0;

    bool operator==(const cache_group_id & other) const {
        return key == other.key && hash_hi == other.hash_hi && hash_lo == other.hash_lo;
    }

    bool operator<(const cache_group_id & other) const {
        if (!(key == other.key)) {
            return key < other.key;
        }

        if (hash_hi != other.hash_hi) {
            return hash_hi < other.hash_hi;
        }

        return hash_lo < other.hash_lo;
    }
};

// the result of an append: the identity the group landed under, and whether any bytes moved
struct cache_group_append {
    cache_group_id id;
    size_t bytes_written = 0; // 0 when the group was already there
    bool   deduped         = false;
};

struct cache_pack_stats {
    size_t n_packs     = 0;
    size_t n_groups    = 0; // indexed groups, referenced or not
    size_t n_referenced = 0;

    size_t bytes_payload   = 0; // payload bytes of the indexed groups
    size_t bytes_cursor    = 0; // what the packs hold, per the index's write cursors
    size_t bytes_file      = 0; // what the pack files claim, apparent size
    size_t bytes_reclaimable = 0; // unreferenced groups plus the dead tail a crash left before its journal record

    size_t n_torn_records = 0; // journal records that were ignored: a torn tail, or a record past the pack's end
    bool   punch_supported = true;
};

class cache_pack_store {
public:
    // `dir` is the cache directory - the same one the spill files live in, the file prefixes differ.
    // `n_window` is stamped into every key this store writes. `pack_max_bytes` rotates the pack files: it
    // bounds how much one file has to hold after a hole is punched, not how big a group can be
    cache_pack_store(std::string dir, std::string model_key, int32_t n_window, size_t pack_max_bytes = 1ull << 30);

    // rebuild the index from the journals. a directory that does not exist is created. a pack whose journal
    // cannot be read is skipped and logged, never deleted: files of another version are not ours to interpret
    bool open(std::string & err);

    // the hash the store keys on. exposed so a caller that has the bytes can name the group it means to write -
    // a record header lists (window, hash) pairs, and the seat computes them as it writes the groups
    static void hash128(const void * data, size_t n, uint64_t & hash_hi, uint64_t & hash_lo);

    // write a group. a group whose key and hash are already indexed is not written again: the bytes the caller
    // handed over are dropped and deduped is set, which is the whole point of the store. false only on an I/O
    // error, which the caller treats as "this snapshot did not land" - the conversation in RAM is unaffected
    bool append(const cache_group_key & key, const void * data, size_t n, cache_group_append & out, std::string & err);

    // append a group whose hash the caller already computed. This is what a server wants: it hashes the payload
    // while it has the bytes in hand, decides what to write, and the payload write and its journal record
    // happen later on a writer thread. `deduped` says the store already held these bytes, in which case nothing
    // was written. A hash the caller got wrong is caught by read()'s verify, not here - the store does not
    // re-hash what it is handed, because that would be the cost this call exists to avoid
    bool append_id(const cache_group_id & id, const void * data, size_t n, bool & deduped, std::string & err);

    bool exists(const cache_group_id & id) const;

    // read a group's payload. `verify` recomputes the hash and fails on a mismatch: a torn page then costs one
    // pass over bytes that were read from disk anyway, and the caller treats it as a lost group (the restore
    // fails and the seat prefills) instead of restoring rows that are not the conversation's
    bool read(const cache_group_id & id, std::vector<uint8_t> & out, bool verify, std::string & err);

    // a record took / dropped this group. nothing is reclaimable while a record holds it; the store never refs
    // or unrefs anything on its own
    bool ref(const cache_group_id & id);
    bool unref(const cache_group_id & id);

    // the caller has finished naming the groups it holds. until this is said, reclaim() does nothing: at startup
    // every group looks unreferenced, and a store that punched before the records had been indexed would delete
    // every conversation in the cache directory. one call, after indexing the records, before the first reclaim
    void mark_seeded();

    bool seeded() const;

    // punch the unreferenced groups out of their packs and drop them from the index. returns the bytes punched.
    // called by the server when it has a moment - not from open(), and not from unref(), so the cost of a
    // reclaim never lands in the middle of a generation. a no-op until mark_seeded()
    size_t reclaim(std::string & err);

    // bytes that would be returned by reclaim() if it ran now
    size_t bytes_reclaimable() const;

    // what the pack files actually hold on disk (st_blocks), as opposed to the size they claim. after a punch the
    // two differ and the difference is the space that came back. 0 where the platform reports neither
    uint64_t bytes_allocated() const;

    size_t n_groups() const;

    size_t n_packs() const;

    cache_pack_stats stats() const;

    // one line: packs, groups, payload, and what is waiting to be punched
    std::string summary() const;

    const std::string & dir()  const { return dir_; }
    const std::string & model_key() const { return model_key_; }

    // the punch granularity. a group's range is padded to this in the pack, so punching it can never clip a
    // neighbour - the filesystem's hole granularity is the page, and 4 KiB is the page everywhere this runs
    static constexpr uint32_t ALIGN = 4096;

    static uint64_t align_up(uint64_t n) {
        return (n + ALIGN - 1) & ~(uint64_t) (ALIGN - 1);
    }

private:
    // the store is one model's: a key's model_key is its own, whatever a caller put there. A record's group list
    // carries the window and the hash and not the model - the file it comes from is already this model's - so a
    // lookup that compared a caller's empty string against the journal's fingerprint would never find a group
    // that came off disk
    cache_group_id own(const cache_group_id & id) const;

    struct entry {
        cache_group_id id;

        int      pack   = -1;   // index into packs_
        uint64_t offset = 0;    // 4 KiB aligned
        uint64_t size   = 0;    // payload bytes, not padded

        int refs = 0;

        // a group that a record has named at least once. refs alone cannot tell a dead group from one that is
        // mid-write - both sit at zero - and punching the second one deletes a conversation that is being
        // written right now. mark_seeded() says which zero-reference entries are dead, ref() marks the rest
        bool lived = false;
    };

    struct pack {
        std::string path;       // pkp-<model_key>-<seq>.pack
        std::string journal;    // pkp-<model_key>-<seq>.log
        uint64_t    seq   = 0;
        uint64_t    cursor = 0; // next aligned write offset, per the index
        uint64_t    file   = 0; // apparent size
    };

    // one journal record. fixed size, self-describing, and carrying a checksum of itself: the only way to tell
    // a torn tail from a record that was written, without a lock or a second file
    struct record {
        uint32_t magic;     // REC_MAGIC
        uint32_t type;      // TYPE_APPEND
        llama_pos pos_lo;
        int32_t  n_window;
        uint64_t model_hash; // of model_key_, so a pack written for another model is not read as this one's
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t offset;
        uint64_t size;
        uint64_t crc;       // over every field above
    };

    static constexpr uint32_t REC_MAGIC   = 0x4C4A5043; // "CJPL"
    static constexpr uint32_t TYPE_APPEND = 1;

    uint64_t model_hash() const;

    // the pack to append to, rotating to a new file when the current one passed pack_max_bytes_. choosing a path
    // cannot fail; writing to it can, and the caller that writes reports that
    pack & current_pack();

    bool journal_append(pack & p, const record & rec, std::string & err);
    bool replay(pack & p);

    static std::string pack_path(const std::string & dir, const std::string & model_key, uint64_t seq);
    static bool parse_pack_name(const std::string & name, const std::string & model_key, uint64_t & seq);

    std::string dir_;
    std::string model_key_;
    int32_t     n_window_;
    size_t      pack_max_bytes_;

    // keyed by group identity: the same window can hold several groups (a conversation rewritten at that
    // window), and a record names the one it wants by hash
    std::map<cache_group_id, entry> index_;

    std::vector<pack> packs_;
    int current_ = -1;

    bool   seeded_ = false;
    size_t n_torn_records_ = 0;

    mutable std::mutex mtx_;
};

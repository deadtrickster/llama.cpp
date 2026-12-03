#pragma once

#include "server-common.h"
#include "server-task.h"
#include "cache-pack.h"

#include <condition_variable>
#include <deque>
#include <functional>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <optional>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // n_tokens of the checkpoints that survive distance-based thinning: placed where a prompt diverged from
    // the cached one with no checkpoint at or below the divergence, so the next prompt sharing that prefix
    // lands on it. kept here because checkpoints themselves are shared and immutable
    std::vector<int64_t> pinned_n_tokens;

    // n_tokens of the checkpoints at the start of a user message: where a retry, an edit or a regeneration
    // of that turn lands. survives thinning; the server keeps the last two turn boundaries
    std::vector<int64_t> turn_start_n_tokens;

    // true once this conversation has rolled back into its own deep history (a restore landed on a non-tip
    // context checkpoint). a conversation that never rolled back only grows append-only, so its deep
    // checkpoints are dead weight and shed first under cache pressure
    bool deep_reuse = false;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_system = -1;
        last_user_pos = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            pinned_n_tokens,
            turn_start_n_tokens,
            deep_reuse,
            n_system,
            last_user_pos,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
};

struct server_prompt_data {
    common_state_buf main;
    common_state_buf drft;

    // [cache-pack] a grouped record's rows between the last whole window and the tip: positions
    // [groups.size()*window, n). Those rows belong to this conversation alone - a shorter prefix would name a
    // different window - so they ride in the record instead of the pack store, which holds one window size and
    // shares what it holds. Empty for a whole-state record and for a grouped one that lands on a boundary
    common_state_buf tail;

    size_t size() const {
        return main.size() + drft.size() + tail.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // [l2-spill] when non-empty, the bulk buffers (data.main, data.drft) live in this file
    // instead of RAM. tokens and checkpoints stay resident, so prefix matching in load()
    // never touches the disk; the checkpoints are shared with the slot and immutable
    std::string spill_path;
    size_t      spill_bytes = 0;

    // the bulk is in RAM. orthogonal to the spill file: a mirrored entry is on disk AND resident
    bool resident = true;

    // [l2-spill] last time this entry was created or hit, for LRU selection
    int64_t t_last_used = 0;

    // a write to disk in flight on the writer thread: the entry's buffers live in the job until
    // poll_writes() applies the result on the server thread. after the positionally-initialized fields on
    // purpose: alloc() builds a state with a positional aggregate initializer
    uint64_t uid           = 0;
    bool     writing       = false;
    bool     write_release = false; // release the RAM copy once the file has landed

    // how far this entry has been degraded under memory pressure. there is one rung:
    //   0 full       nothing shed
    //   1 no draft   MTP draft state dropped; a restore loses acceptance until MTP warms up again
    // and after it nothing is left to shed, so the caller spills the entry.
    //
    // The two checkpoint-thinning rungs this used to have (1: drop the middle checkpoints, keep the newest and
    // the oldest anchor; 2: keep only the newest) are retired. A checkpoint is no longer just a rollback point
    // the slot happens to have: it is the only state below an entry's tip, the grid puts those depths somewhere
    // the cache can plan around, and a spill file carries them - so thinning freed RAM by deleting the resume
    // points of a conversation, made the entry's mirror stale (and the disk copy went with it), and left the
    // next turn of that conversation re-prefilling. Shedding the draft state costs acceptance and nothing else;
    // everything else is what the disk tier is for.
    int degrade_level = 0;

    // [cache-grid] the checkpoints whose *state* the spill file carries, in the order the file carries them,
    // and how many bytes each one is. an entry indexed from disk at startup has no checkpoint objects in RAM,
    // and a checkpoint object with no state is a trap: common_prompt_checkpoint::load_tgt() answers true for
    // an empty buffer, so a reuse loop that picked one would skip tokens it never computed. these stay
    // metadata until unspill() reads the bytes and turns them into real checkpoints. an entry this process
    // spilled keeps its own live checkpoint objects, so for it this stays empty.
    // after the positionally-initialized fields on purpose, like the block above
    std::vector<common_prompt_checkpoint> spilled_checkpoints;
    std::vector<uint64_t>                 spilled_ckpt_bytes;

    // [cache-pack] the record carries a tail block after the checkpoint states: the rows between the last whole
    // window and the tip. Read by unspill() into data.tail, installed by install_groups() after the groups
    bool spilled_tail = false;

    // [cache-pack] the groups this entry's record names, in window order, when the entry was written as groups
    // (--cache-group-tokens). It is also the conversation's group cursor: a later write-through of the same
    // seat continues at groups.size() instead of re-reading the rows that are already in a pack. An entry
    // indexed from an older whole-state file has none, and an entry whose record went away has none either -
    // which costs a re-extraction of the prefix and not the bytes, because the store dedups what is already
    // there
    std::vector<cache_group_id> groups;

    // [cache-pack] data.main of a restored grouped entry is the record's PARTIAL_ONLY payload - the state a span
    // does not carry - and the rows are named by `groups` above. Its file is therefore already the complete
    // representation of the conversation, and writing the entry out again as a v4 record would write that partial
    // as if it were the KV. Set by the restore; nothing else clears it, because the only way to get whole rows
    // into data.main is a fresh snapshot from a seat, which writes its own record
    bool main_is_partial = false;

    // [cache-index] this entry came from a record whose manifest never landed: the scan kept only the whole row
    // groups the pack store still held and cut the tokens to that boundary, so the file names more groups than the
    // entry does and its tail section is not part of this conversation. Read-path only - a salvaged entry writes a
    // record of its own, with a manifest, when it is next saved
    bool salvaged = false;

    static constexpr int DEGRADE_MAX = 1; // one rung: the draft state. see degrade_level above

    bool can_degrade() const { return resident && !writing && degrade_level < DEGRADE_MAX && !main_is_partial; }

    bool spilled()  const { return !spill_path.empty(); }
    bool mirrored() const { return spilled() && resident; }

    // RAM footprint: a non-resident entry costs only its checkpoints + metadata
    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }

    // total bytes held, wherever they are
    size_t size_total() const {
        return resident ? size() : spill_bytes + size();
    }

    // bytes the entry's state buffers MAP (slab capacity): what RSS sees. size() is what the entry uses; the
    // gap is the slab pool's rounding and reuse slack (measured: 146 GB of RSS behind a 55.5 GB size() total)
    size_t mapped() const {
        // resident or not: a slab an entry still owns is mapped (a released entry used to keep its slab)
        size_t res = data.main.capacity() + data.drft.capacity() + data.tail.capacity();
        for (const auto & c : prompt.checkpoints) {
            res += c->data_tgt.capacity() + c->data_dft.capacity() + c->data_spec.capacity();
        }
        return res;
    }
};

// [cache-wt] the write-through permit used when --cache-wt-permit-mib is 0: RAM/128, clamped to 128 MiB..1 GiB
size_t server_prompt_cache_wt_permit_default();

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, std::string disk_dir = "", int64_t limit_disk_mib = 0) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : (size_t) limit_size_mib);
        this->limit_tokens = limit_tokens;
        this->disk_dir     = std::move(disk_dir);
        this->limit_disk   = 1024ull*1024ull*(limit_disk_mib < 0 ? 0 : (size_t) limit_disk_mib);
    }

    ~server_prompt_cache();

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // [l2-spill] directory for the level-2 (disk) tier. Empty = disabled, in
    // which case update() drops evicted entries as before
    std::string disk_dir;

    // [l2-spill] cap on total spilled bytes, 0 = no limit. Without this the tier
    // grows without bound: spilled entries do not count toward limit_size, which
    // also collapses the size_per_token estimate that drives limit_tokens
    size_t limit_disk = 0;

    // an entry with t_last_used newer than this many seconds is "active" and stays resident while older
    // entries spill first; 0 = every resident entry is active (LRU decides)
    int64_t active_seconds = 0;

    // a spilled entry older than this many seconds is reaped from disk regardless of size; 0 = size-only
    int64_t reap_seconds = 0;

    // [cache-rank] the model keeps its sequence state at one position per sequence instead of in per-token rows
    // (a recurrent or hybrid model). such an entry can serve a request only from a depth where it holds a state:
    // its own tip, or a context checkpoint whose state is really there. find_better() ranks on that depth; see
    // l2_restorable_depth()
    bool state_recurrent = false;

    size_t disk_size() const;

    // writes to disk run on one writer thread. spill() hands the entry's buffers to a job, enqueues it and
    // returns; the server thread applies finished writes in poll_writes(): the path and size, the buffers
    // (back, for a mirror or a failed write; dropped for a landed spill), the log line. a 17 GB spill took
    // 4.5 s of the server thread before, and every generation stood still for it
    struct l2_write_job;
    std::thread                                 l2_thread;
    std::mutex                                  l2_mtx;
    std::condition_variable                     l2_cv;
    std::deque<std::shared_ptr<l2_write_job>>   l2_queue;
    std::vector<std::shared_ptr<l2_write_job>>  l2_done;
    size_t                                      l2_in_flight = 0;
    bool                                        l2_stop      = false;
    uint64_t                                    uid_next     = 1;
    void l2_worker();
    void l2_enqueue(std::shared_ptr<l2_write_job> job);
    void poll_writes();                                   // apply finished writes (server thread)
    void wait_write(server_prompt_cache_state & state);   // block until this entry's write has landed
    void wait_writes();                                   // block until nothing is in flight
    size_t pending_release_bytes()  const;                // RAM that in-flight spills will release
    size_t pending_release_tokens() const;

    // whether the RAM tier holds enough of its limit that an idle sleep would reclaim something worth the
    // reload it costs: >= 3/4 of the limit, and only when a limit is set. draining a few-GiB cache against
    // an 80-GiB budget evicts the only resident conversation for nothing
    bool under_ram_pressure() const {
        return limit_size > 0 && size() * 4 >= limit_size * 3;
    }

    // sanitized model tag + fingerprint, e.g. "tinyllama_2-3fa1...". part of every spill file name, so two
    // models can share a disk_dir and their entries can never be mistaken for each other
    std::string model_key = "unknown";

    // an mmproj is loaded: needed to deserialize prompt tokens out of a spill file header, since
    // media chunks are only valid with one
    bool has_mtmd = false;

    // write an entry to disk. with release_ram (the default) its bulk leaves RAM - the eviction; without,
    // it is a write-through mirror that leaves the entry resident
    bool spill(server_prompt_cache_state & state, bool release_ram = true);

    bool mirror(server_prompt_cache_state & state) { return spill(state, /*release_ram*/ false); }

    // [cache-wt] write-through during prefill. `wt_tokens` is the minimum distance past the seat's written
    // point that makes a chunk worth a write (0 = off); `wt_permit_bytes` caps the host bytes the writer may
    // hold at once and is charged at submit, released when the result is applied. 0 = unlimited
    int32_t wt_tokens       = 0;
    size_t  wt_permit_bytes = 0;
    size_t  wt_staged_bytes = 0;

    // [cache-wt] `--cache-wt-tokens -1`: the boundary is a measurement and not a constant. A snapshot's rows are
    // written once - the seat's cursor is the group list, so a window is never copied twice - and its non-row
    // state (the part a span does not carry, plus the draft state and the checkpoint states the record travels
    // with) is rewritten at every boundary. That second term is the whole of the amplification, so the boundary
    // worth taking is the one where the rows written in a span are WT_AUTO_RATIO times the record's own bytes:
    // an amplification of 1 + 1/RATIO, computed from this model's sizes. Measured on the qwen4exp dummy, one
    // snapshot per 32-token group costs 3.9x the state and one per 128 tokens costs 1.0x - a constant that is
    // right for one shape is wrong for the other, and a recurrent model with a 112 MiB state and 24 KiB/token
    // rows is a third shape again. Auto is on only where row groups are: a whole-state snapshot cannot be
    // priced this way, and the expensive form is exactly what the flag is meant to avoid
    bool wt_auto = false;

    // the cadence until the first grouped snapshot prices it, and the ratio the price is set at
    static constexpr int32_t WT_AUTO_START = 4096;
    static constexpr int32_t WT_AUTO_RATIO = 2;

    // [cache-pack] the row-group window, in tokens. With it set, a write-through snapshot writes the groups of
    // positions past the ones this conversation already has on disk - into append-only packs beside the spill
    // files - and its record names those groups instead of carrying a copy of the whole state. 0 = off, which
    // keeps the whole-state snapshot phase 1 measured at 4.1x. Set by --cache-group-tokens
    int32_t group_tokens = 0;

    // the group store, opened by open_packs() when the window and the disk tier are both set. Null when the
    // feature is off, which is every path that is not a group write-through
    std::unique_ptr<cache_pack_store> packs;

    // open the pack store over disk_dir for this model. Called once at startup, after model_key is known; a
    // store that cannot be opened is a logged failure and write-through falls back to whole-state snapshots
    bool open_packs(std::string & err);

    // [cache-pack] whether a snapshot of this context should be written as groups: the window, an open store,
    // and a model whose serializer can produce a position window at all
    bool groups_enabled(llama_context * ctx_tgt) const;

    // stage a snapshot of a live sequence's state at `n_tokens` prompt tokens and queue it to the disk tier.
    // the seat keeps its KV: the entry this creates holds no buffers, only the tokens that name the file.
    // returns the bytes staged, 0 when the chunk was skipped (no disk tier, permit exhausted, tokens that
    // cannot be serialized) - the caller leaves its cursor where it was and tries again at the next boundary
    size_t write_through(const server_prompt & prompt, int n_tokens, llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id);

    // [cache-pack] the group form of the above: the groups of positions [groups_in.size() * group_tokens,
    // n_groups * group_tokens) are read out of the sequence with the position-window serializer, appended to
    // the pack store, and named in the record this writes. `groups_out` comes back as the whole list the record
    // covers, in window order; an empty-hash entry means a window that held no rows, which is a thing a
    // windowed cache does and not a gap to retry
    //
    // `tail` writes the record for the whole prompt instead of for the last whole window: the rows between
    // n_groups * group_tokens and n_tokens ride in the record itself. A release asks for it, so a conversation's
    // tip is a grouped record and not a whole-state copy of everything the groups already hold
    size_t write_through_groups(const server_prompt & prompt, int n_tokens,
                                const std::vector<cache_group_id> & groups_in,
                                llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id,
                                std::vector<cache_group_id> & groups_out, bool tail = false);

    // true when the file of an entry already on disk holds exactly `prompt`'s state, so saving it is a
    // metadata update instead of another copy. `n_written` is the seat's write-through cursor: the file is
    // trusted for the length the seat itself submitted, for nothing longer or shorter
    bool adopt_disk_copy(const server_prompt & prompt, int n_written);

    // [cache-restore] a spilled state comes back in units of this many MiB, and `restore_yield` runs each
    // unit with the task queue drained around it, so a multi-gigabyte read does not hold the server thread
    // for its whole length. unit 0 = read it in one go; no callback = run the unit inline
    int32_t restore_unit_mib = 0;
    std::function<void(const std::function<void()> &)> restore_yield;

    // [cache-grid] how many bytes of checkpoint state one spill file may carry (0 = metadata only), and how
    // many checkpoints at most. the newest ones win, because the reuse loop looks for the deepest checkpoint
    // below where the next request diverges, and a regeneration diverges near the end. the count bounds what
    // one conversation costs a model whose recurrent state is large: for those, a checkpoint is a full copy
    // of the state, not a slice of a KV cache
    size_t spill_ckpt_bytes = 0;
    int    spill_ckpt_max   = 8;

    // shed one rung of fidelity from `state`, freeing RAM without making it unusable. false once nothing
    // is left to shed, which is the caller's signal to spill it instead
    bool degrade(server_prompt_cache_state & state);

    // shed one rung from the least degraded, then least recently used, entry. false when nothing can shed
    bool degrade_one();

    // `state` is on disk now: the disk-only index entries that are earlier snapshots of the same conversation
    // (a prefix of it, no RAM) have served their purpose and their files go. called once a write has landed,
    // never before - between a longer snapshot's save into RAM and its mirror, the older file is the only
    // copy of the conversation a crash leaves
    void release_superseded(const server_prompt_cache_state & state);

    // read an entry's bulk buffers back from disk
    bool unspill(server_prompt_cache_state & state);

    // [cache-pack] put a grouped entry's state into a sequence: the record's partial first, then its groups in
    // window order. The sequence is emptied first - a whole-state restore gets that from state_read(), a grouped
    // one has to ask for it, because neither the partial nor a span clears what is there. False on a group that
    // is gone or does not hash to what the record says, after rolling the sequence back to empty
    bool install_groups(server_prompt_cache_state & state, llama_context * ctx, llama_seq_id seq_id);

    // [cache-pack] punch the row groups no record names any more. Driven by the disk budget (trim_disk), not by
    // every drop: a punch costs a syscall per group and the moment it matters is the moment the tier is full.
    // Nothing before mark_seeded() punches anything, because at startup every group looks unnamed
    size_t reclaim_packs();

    // [cache-pack] point an entry at the groups its record names, taking the store's references on the new ones
    // and dropping the ones it named before. A group is alive for as long as a record names it
    void set_entry_groups(server_prompt_cache_state & state, std::vector<cache_group_id> groups);

    // [cache-pack] the groups of the entry load() put into a seat, for the seat to take as its write cursor: the
    // record says which windows are on disk, and the seat continues from there instead of re-extracting the
    // prefix. Set by a successful load and cleared by whoever reads it, so it cannot outlive the load it describes
    std::vector<cache_group_id> loaded_groups;

    // delete spill files owned by processes that no longer exist
    void sweep_orphans() const;

    // drop least-recently-used spilled entries until limit_disk holds
    void trim_disk();

    // move every still-resident entry to disk. called on shutdown and on the sleep path, where the
    // alternative is throwing the whole cache away
    void spill_all();

    // write every resident entry through to disk, unconditionally: the periodic --cache-spill-seconds safety
    // net against power loss. activity orders eviction, not the mirror
    void mirror_resident();

    // adopt this model's spill files left by a previous run. only the headers are read, so the entries
    // come back marked spilled(): tokens resident for prefix matching, bulk on disk until a hit pays
    void index_disk();

    // erase an entry and its spill file, if any
    std::list<server_prompt_cache_state>::iterator erase(std::list<server_prompt_cache_state>::iterator it);

    size_t size() const;

    size_t n_tokens() const;

    // slab capacity behind size(): the RSS the resident entries cost
    size_t mapped() const;

    // tokens held by the entries that still count toward limit_size, which is what the token limit is about.
    // n_tokens() also counts the spilled ones, and those are the disk budget's business
    size_t n_tokens_resident() const;

    // tokens of the largest entry in the RAM tier: what a shrink of the KV pool must leave room for, a
    // restore being all-or-nothing. the disk tier is not counted - see pool_restore_floor()
    size_t n_tokens_largest_resident() const;

    // true when some entry already holds `prompt` in full - the test alloc() uses to skip a save, exposed
    // so a caller can tell "already cached" (fine) from "refused for size" (a conversation about to be lost)
    bool contains(const server_prompt & prompt) const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // the entry load() would restore for `tokens_new` into a slot holding `prompt`, or nullptr: the same
    // choice load() makes, exposed so the caller can make room for it BEFORE load() asks the KV cache for
    // the cells (state_read_meta finds them all or fails, and then the conversation is prefilled)
    const server_prompt_cache_state * find(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

private:
    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
